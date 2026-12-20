"""
SignBridge Desktop GUI (Tkinter).

Supports two independent recognition modes:
  1. Static Recognition:
     Webcam -> MediaPipe (21 landmarks) -> 42/70 Features -> Random Forest -> Fuzzy Logic -> Output
  2. Dynamic ISL Recognition:
     Webcam -> MediaPipe (3D tracking) -> Temporal Sequence -> DTW Matching -> Fuzzy Decision -> Isolated ISL Word

Architecture note:
  Webcam capture and MediaPipe/model inference run in a dedicated background
  thread so the Tkinter main thread stays responsive on CPU-only laptops.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamic.dynamic_inference import (
    MAX_RECORDING_FRAMES,
    DynamicGestureRecognizer,
    DynamicRecognitionResult,
)
from dynamic.landmark_features import extract_two_hand_frame
from src.dataset import DEFAULT_MODEL_PATH
from src.fuzzy_engine import (
    DECISION_ACCEPT,
    DECISION_REJECT,
    DECISION_WAIT,
    DYNAMIC_ACCEPT,
    DYNAMIC_REJECT,
    DYNAMIC_RETRY,
)
from src.inference import GestureRecognizer, RecognitionFrameResult
from src.sentence_builder import SentenceBuilder
from src.speech_engine import SpeechEngine


MODE_STATIC = "static"
MODE_DYNAMIC = "dynamic"
MODE_HYBRID = "hybrid"


class SignBridgeApp:
    """Main Tkinter desktop application supporting Static and Dynamic ISL recognition."""

    PREVIEW_WIDTH = 620
    PREVIEW_HEIGHT = 440
    UI_POLL_MS = 30

    def __init__(
        self,
        root: tk.Tk,
        model_path: Path = DEFAULT_MODEL_PATH,
        camera_index: int = 0,
        initial_mode: str = MODE_STATIC,
    ) -> None:
        self.root = root
        self.root.title("SignBridge - Static & Dynamic ISL Communication Assistant")
        self.root.geometry("1180x780")
        self.root.minsize(1040, 700)
        self.root.configure(bg="#F3F5F8")

        self.model_path = Path(model_path)
        self.camera_index = camera_index
        self.cap: Optional[cv2.VideoCapture] = None

        self._camera_stop_event = threading.Event()
        self._camera_thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._mode_lock = threading.Lock()
        valid_modes = (MODE_STATIC, MODE_DYNAMIC, MODE_HYBRID)
        self._active_mode: str = initial_mode if initial_mode in valid_modes else MODE_STATIC
        self._auto_capture_dynamic: bool = True
        self._hybrid_prev_hand: Optional[np.ndarray] = None
        self._hybrid_motion_frames: int = 0
        self._hybrid_suppress_static_until: float = 0.0
        self._latest_packet: Optional[Tuple[int, np.ndarray, str, Optional[RecognitionFrameResult], bool, float]] = None
        self._pending_cam_error: Optional[str] = None
        self._pending_dynamic_result: Optional[DynamicRecognitionResult] = None
        self._last_rendered_seq = -1

        self.camera_running = False
        self._after_id: Optional[str] = None
        self._photo_image: Optional[ImageTk.PhotoImage] = None

        self.sentence_builder = SentenceBuilder(max_history=25)
        self.speech_engine = SpeechEngine(rate=165, volume=1.0)
        self.recognizer: Optional[GestureRecognizer] = None
        self.dynamic_recognizer: Optional[DynamicGestureRecognizer] = None
        self._model_error: Optional[str] = None
        self._latest_result: Optional[RecognitionFrameResult] = None
        self._last_dynamic_word: Optional[str] = None

        self._total_inference_ms = 0.0
        self._last_handled_seq = -1
        self._suppress_text_sync = False

        # Tk variables
        self.mode_var = tk.StringVar(value=MODE_DYNAMIC if initial_mode == MODE_DYNAMIC else MODE_STATIC)
        self.hybrid_var = tk.BooleanVar(value=(initial_mode == MODE_HYBRID))
        self.camera_status_var = tk.StringVar(value="Camera: Initializing...")
        self.model_status_var = tk.StringVar(value="Models: Loading...")
        self.gesture_var = tk.StringVar(value="---")
        self.decision_var = tk.StringVar(value="Waiting for camera")
        self.reliability_var = tk.StringVar(value="Reliability / Quality: 0.0%")
        self.conf_stab_var = tk.StringVar(value="Confidence: 0.00  |  Stability: 0.00")
        self.fuzzy_sets_var = tk.StringVar(value="Fuzzy Details: -")
        self.auto_add_var = tk.BooleanVar(value=True)
        self.auto_speak_var = tk.BooleanVar(value=False)
        self.smart_grammar_var = tk.BooleanVar(value=True)
        self.auto_capture_var = tk.BooleanVar(value=True)
        self.tts_status_var = tk.StringVar(
            value="TTS: Ready (offline)" if self.speech_engine.available else "TTS: Unavailable"
        )
        self.stats_var = tk.StringVar(
            value="Frames: 0 | FPS: 0.0 | Avg Latency: 0.0 ms"
        )

        self._init_recognizers()
        self._build_ui()
        self._sync_mode_controls()
        self.root.bind("<KeyPress-r>", self._on_hotkey_record)
        self.root.bind("<KeyPress-R>", self._on_hotkey_record)
        self.root.bind("<KeyPress-s>", self._on_hotkey_stop)
        self.root.bind("<KeyPress-S>", self._on_hotkey_stop)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self._poll_ui()
        self.root.after(150, self.start_camera)

    def _init_recognizers(self) -> None:
        static_msg = "Static: Error"
        try:
            self.recognizer = GestureRecognizer(model_path=self.model_path)
            n_cls = len(self.recognizer.model.classes_)
            static_msg = f"Static: {n_cls} signs ({self.recognizer.feature_mode})"
        except Exception as exc:
            self.recognizer = None
            self._model_error = str(exc)

        dyn_msg = "Dynamic ISL: 0 templates"
        try:
            self.dynamic_recognizer = DynamicGestureRecognizer()
            counts = self.dynamic_recognizer.matcher.template_counts()
            total_t = sum(counts.values())
            dyn_msg = f"Dynamic ISL: {len(counts)} signs ({total_t} templates)"
        except Exception as exc:
            self.dynamic_recognizer = None
            dyn_msg = f"Dynamic ISL: Error ({exc})"

        self.model_status_var.set(f"{static_msg}  |  {dyn_msg}")

    def _refresh_model_status_banner(self) -> None:
        static_msg = (
            f"Static: {len(self.recognizer.model.classes_)} signs ({self.recognizer.feature_mode})"
            if self.recognizer is not None
            else "Static: Unavailable"
        )
        if self.dynamic_recognizer is not None:
            counts = self.dynamic_recognizer.matcher.template_counts()
            dyn_msg = f"Dynamic ISL: {len(counts)} signs ({sum(counts.values())} templates)"
        else:
            dyn_msg = "Dynamic ISL: Unavailable"
        self.model_status_var.set(f"{static_msg}  |  {dyn_msg}")

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # Header bar
        header = tk.Frame(self.root, bg="#1E293B", padx=16, pady=10)
        header.pack(fill=tk.X)

        tk.Label(
            header,
            text="SignBridge",
            font=("Segoe UI", 16, "bold"),
            fg="#FFFFFF",
            bg="#1E293B",
        ).pack(side=tk.LEFT)
        tk.Label(
            header,
            text="  Static & Dynamic ISL Communication Assistant (Limited Vocabulary)",
            font=("Segoe UI", 10),
            fg="#CBD5E1",
            bg="#1E293B",
        ).pack(side=tk.LEFT, padx=(6, 0))
        tk.Label(
            header,
            textvariable=self.model_status_var,
            font=("Segoe UI", 9),
            fg="#93C5FD",
            bg="#1E293B",
        ).pack(side=tk.RIGHT)

        # Mode Selector Bar
        mode_bar = tk.Frame(self.root, bg="#E2E8F0", padx=16, pady=7)
        mode_bar.pack(fill=tk.X)

        tk.Label(
            mode_bar,
            text="Recognition Mode:",
            font=("Segoe UI", 9, "bold"),
            fg="#1E293B",
            bg="#E2E8F0",
        ).pack(side=tk.LEFT, padx=(0, 10))

        tk.Radiobutton(
            mode_bar,
            text="Static Recognition",
            variable=self.mode_var,
            value=MODE_STATIC,
            command=self._on_mode_changed,
            bg="#E2E8F0",
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            fg="#0F172A",
        ).pack(side=tk.LEFT, padx=(0, 14))

        tk.Radiobutton(
            mode_bar,
            text="Dynamic ISL Recognition",
            variable=self.mode_var,
            value=MODE_DYNAMIC,
            command=self._on_mode_changed,
            bg="#E2E8F0",
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            fg="#0F172A",
        ).pack(side=tk.LEFT, padx=(0, 12))

        self.hybrid_chk = tk.Checkbutton(
            mode_bar,
            text="Hybrid (Static + Dynamic)",
            variable=self.hybrid_var,
            command=self._on_toggle_hybrid,
            bg="#E2E8F0",
            activebackground="#E2E8F0",
            font=("Segoe UI", 9, "bold"),
            fg="#1D4ED8",
        )
        self.hybrid_chk.pack(side=tk.LEFT, padx=(0, 14))

        self.start_rec_btn = ttk.Button(mode_bar, text="Start Recording", command=self.start_dynamic_recording)
        self.start_rec_btn.pack(side=tk.LEFT, padx=(10, 4))

        self.stop_rec_btn = ttk.Button(mode_bar, text="Stop Recording", command=self.stop_dynamic_recording)
        self.stop_rec_btn.pack(side=tk.LEFT, padx=4)

        self.auto_cap_chk = ttk.Checkbutton(
            mode_bar,
            text="Auto-capture sign",
            variable=self.auto_capture_var,
            command=self._on_toggle_auto_capture,
        )
        self.auto_cap_chk.pack(side=tk.LEFT, padx=(10, 4))

        self.reload_dyn_btn = ttk.Button(mode_bar, text="Reload Templates", command=self.reload_dynamic_templates)
        self.reload_dyn_btn.pack(side=tk.RIGHT)

        # Main split area (LEFT: webcam, RIGHT: recognition + output)
        main_frame = tk.Frame(self.root, bg="#F3F5F8", padx=12, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        main_frame.columnconfigure(0, weight=3)
        main_frame.columnconfigure(1, weight=2)
        main_frame.rowconfigure(0, weight=1)

        # ---------------- LEFT PANEL ----------------
        left_panel = tk.LabelFrame(
            main_frame,
            text=" Live Camera & Hand Landmark Tracking ",
            font=("Segoe UI", 10, "bold"),
            bg="#FFFFFF",
            fg="#1E293B",
            padx=10,
            pady=10,
        )
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.video_label = tk.Label(
            left_panel,
            bg="#0F172A",
            fg="#94A3B8",
            text="Camera feed will appear here",
            font=("Segoe UI", 11),
            width=72,
            height=22,
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        cam_bar = tk.Frame(left_panel, bg="#FFFFFF", pady=8)
        cam_bar.pack(fill=tk.X)

        self.camera_status_label = tk.Label(
            cam_bar,
            textvariable=self.camera_status_var,
            font=("Segoe UI", 9, "bold"),
            fg="#334155",
            bg="#FFFFFF",
        )
        self.camera_status_label.pack(side=tk.LEFT)

        self.cam_toggle_btn = ttk.Button(cam_bar, text="Stop Camera", command=self.toggle_camera)
        self.cam_toggle_btn.pack(side=tk.RIGHT, padx=(6, 0))

        # ---------------- RIGHT PANEL ----------------
        right_panel = tk.Frame(main_frame, bg="#F3F5F8")
        right_panel.grid(row=0, column=1, sticky="nsew")

        rec_card = tk.LabelFrame(
            right_panel,
            text=" Predicted Sign & Recognition Status ",
            font=("Segoe UI", 10, "bold"),
            bg="#FFFFFF",
            fg="#1E293B",
            padx=12,
            pady=10,
        )
        rec_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            rec_card,
            text="Predicted Sign",
            font=("Segoe UI", 9),
            fg="#64748B",
            bg="#FFFFFF",
        ).pack(anchor="w")

        tk.Label(
            rec_card,
            textvariable=self.gesture_var,
            font=("Segoe UI", 24, "bold"),
            fg="#0F172A",
            bg="#FFFFFF",
        ).pack(anchor="w", pady=(2, 6))

        self.decision_badge = tk.Label(
            rec_card,
            textvariable=self.decision_var,
            font=("Segoe UI", 10, "bold"),
            fg="#FFFFFF",
            bg="#64748B",
            padx=10,
            pady=5,
        )
        self.decision_badge.pack(fill=tk.X, pady=(0, 8))

        tk.Label(
            rec_card,
            textvariable=self.reliability_var,
            font=("Segoe UI", 10, "bold"),
            fg="#1E293B",
            bg="#FFFFFF",
        ).pack(anchor="w")

        self.reliability_bar = ttk.Progressbar(rec_card, orient="horizontal", mode="determinate", maximum=100)
        self.reliability_bar.pack(fill=tk.X, pady=(4, 6))

        tk.Label(
            rec_card,
            textvariable=self.conf_stab_var,
            font=("Segoe UI", 9),
            fg="#334155",
            bg="#FFFFFF",
        ).pack(anchor="w")

        tk.Label(
            rec_card,
            textvariable=self.fuzzy_sets_var,
            font=("Segoe UI", 8),
            fg="#64748B",
            bg="#FFFFFF",
        ).pack(anchor="w", pady=(2, 0))

        comm_card = tk.LabelFrame(
            right_panel,
            text=" Word / Sentence Output & Speech ",
            font=("Segoe UI", 10, "bold"),
            bg="#FFFFFF",
            fg="#1E293B",
            padx=12,
            pady=10,
        )
        comm_card.pack(fill=tk.BOTH, expand=True)

        opts_row = tk.Frame(comm_card, bg="#FFFFFF")
        opts_row.pack(fill=tk.X, pady=(0, 6))
        self.auto_add_chk = ttk.Checkbutton(
            opts_row,
            text="Auto-add signs",
            variable=self.auto_add_var,
        )
        self.auto_add_chk.pack(side=tk.LEFT)
        self.smart_grammar_chk = ttk.Checkbutton(
            opts_row,
            text="Smart grammar",
            variable=self.smart_grammar_var,
            command=self._on_toggle_grammar,
        )
        self.smart_grammar_chk.pack(side=tk.LEFT, padx=(10, 0))
        ttk.Checkbutton(
            opts_row,
            text="Auto-speak word",
            variable=self.auto_speak_var,
        ).pack(side=tk.RIGHT)

        tk.Label(
            comm_card,
            text="Output Area (Editable):",
            font=("Segoe UI", 9),
            fg="#64748B",
            bg="#FFFFFF",
        ).pack(anchor="w")

        self.sentence_text = tk.Text(
            comm_card,
            height=5,
            wrap=tk.WORD,
            font=("Segoe UI", 12),
            bd=1,
            relief=tk.SOLID,
            padx=8,
            pady=6,
        )
        self.sentence_text.pack(fill=tk.BOTH, expand=True, pady=(4, 8))
        self.sentence_text.bind("<KeyRelease>", self._on_sentence_edited)

        btn_row_1 = tk.Frame(comm_card, bg="#FFFFFF")
        btn_row_1.pack(fill=tk.X, pady=(0, 6))
        self.add_word_btn = ttk.Button(btn_row_1, text="Add Word", command=self.add_current_word)
        self.add_word_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(btn_row_1, text="Remove Last", command=self.remove_last_word).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=4
        )
        ttk.Button(btn_row_1, text="Clear Output", command=self.clear_sentence).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0)
        )

        btn_row_2 = tk.Frame(comm_card, bg="#FFFFFF")
        btn_row_2.pack(fill=tk.X, pady=(0, 6))
        self.speak_btn = ttk.Button(btn_row_2, text="Speak Sentence", command=self.speak_sentence)
        self.speak_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        self.stop_speak_btn = ttk.Button(btn_row_2, text="Stop Speech", command=self.stop_speech)
        self.stop_speak_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))

        tk.Label(
            comm_card,
            textvariable=self.tts_status_var,
            font=("Segoe UI", 8),
            fg="#475569",
            bg="#FFFFFF",
        ).pack(anchor="w")

        # ---------------- BOTTOM PANEL ----------------
        bottom_panel = tk.LabelFrame(
            self.root,
            text=" Recent Gesture History & Recognition Statistics ",
            font=("Segoe UI", 10, "bold"),
            bg="#FFFFFF",
            fg="#1E293B",
            padx=12,
            pady=8,
        )
        bottom_panel.pack(fill=tk.X, padx=12, pady=(0, 10))

        self.history_list = tk.Listbox(
            bottom_panel,
            height=4,
            font=("Consolas", 9),
            bd=1,
            relief=tk.SOLID,
        )
        self.history_list.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            bottom_panel,
            textvariable=self.stats_var,
            font=("Segoe UI", 9),
            fg="#334155",
            bg="#FFFFFF",
        ).pack(anchor="w")

        if self._model_error and self.mode_var.get() == MODE_STATIC:
            messagebox.showerror("Static Model Load Error", self._model_error)

    # ---------------- Mode Switching & Dynamic Recording ----------------
    def _sync_mode_controls(self) -> None:
        mode = self._active_mode
        if mode == MODE_DYNAMIC:
            is_rec = bool(self.dynamic_recognizer and self.dynamic_recognizer.recording)
            self.start_rec_btn.configure(state=tk.DISABLED if is_rec else tk.NORMAL)
            self.stop_rec_btn.configure(state=tk.NORMAL if is_rec else tk.DISABLED)
            self.auto_cap_chk.configure(state=tk.NORMAL)
            self.reload_dyn_btn.configure(state=tk.NORMAL)
            self.add_word_btn.configure(state=tk.DISABLED)
            self.auto_add_chk.configure(state=tk.NORMAL)
            self.smart_grammar_chk.configure(state=tk.DISABLED)
        elif mode == MODE_HYBRID:
            self.start_rec_btn.configure(state=tk.DISABLED)
            self.stop_rec_btn.configure(state=tk.DISABLED)
            self.auto_cap_chk.configure(state=tk.DISABLED)
            self.reload_dyn_btn.configure(state=tk.NORMAL)
            self.add_word_btn.configure(state=tk.NORMAL)
            self.auto_add_chk.configure(state=tk.NORMAL)
            self.smart_grammar_chk.configure(state=tk.NORMAL)
        else:
            self.start_rec_btn.configure(state=tk.DISABLED)
            self.stop_rec_btn.configure(state=tk.DISABLED)
            self.auto_cap_chk.configure(state=tk.DISABLED)
            self.reload_dyn_btn.configure(state=tk.DISABLED)
            self.add_word_btn.configure(state=tk.NORMAL)
            self.auto_add_chk.configure(state=tk.NORMAL)
            self.smart_grammar_chk.configure(state=tk.NORMAL)

    def _on_toggle_auto_capture(self) -> None:
        with self._mode_lock:
            self._auto_capture_dynamic = bool(self.auto_capture_var.get())
            if self.dynamic_recognizer is not None:
                self.dynamic_recognizer.cancel_recording()
        self._sync_mode_controls()
        if self._active_mode == MODE_DYNAMIC:
            if self._auto_capture_dynamic:
                self.decision_var.set("Auto-capture ON: perform sign, pause/lower hand to classify")
            else:
                self.decision_var.set("Manual mode: click 'Start Recording' (or press R)")

    def _on_hotkey_record(self, event=None) -> None:
        if self.focus_get() is self.sentence_text:
            return
        if self._active_mode == MODE_DYNAMIC:
            self.start_dynamic_recording()

    def _on_hotkey_stop(self, event=None) -> None:
        if self.focus_get() is self.sentence_text:
            return
        if self._active_mode == MODE_DYNAMIC:
            self.stop_dynamic_recording()

    def _on_toggle_hybrid(self) -> None:
        if self.hybrid_var.get():
            self._apply_active_mode(MODE_HYBRID)
        else:
            self._apply_active_mode(self.mode_var.get())

    def _on_mode_changed(self) -> None:
        self.hybrid_var.set(False)
        self._apply_active_mode(self.mode_var.get())

    def _apply_active_mode(self, mode: str) -> None:
        with self._mode_lock:
            self._active_mode = mode
            self._hybrid_prev_hand = None
            self._hybrid_motion_frames = 0
            self._hybrid_suppress_static_until = 0.0
            if self.recognizer is not None:
                self.recognizer.reset_temporal_state()
            if self.dynamic_recognizer is not None:
                self.dynamic_recognizer.cancel_recording()
                if mode in (MODE_DYNAMIC, MODE_HYBRID):
                    self.dynamic_recognizer.reload_templates()

        self._refresh_model_status_banner()
        self._sync_mode_controls()
        if mode == MODE_DYNAMIC:
            counts = self.dynamic_recognizer.matcher.template_counts() if self.dynamic_recognizer else {}
            if not counts:
                self.gesture_var.set("No Templates")
                self.decision_var.set("Collect dynamic ISL signs first (run_collect_dynamic.bat)")
                self.decision_badge.configure(bg="#D97706")
            else:
                self.gesture_var.set("Ready")
                if self._auto_capture_dynamic:
                    self.decision_var.set("Auto-capture ON: raise hand & sign, then pause/lower hand")
                else:
                    self.decision_var.set("Click 'Start Recording' (or press R) to sign one ISL word")
                self.decision_badge.configure(bg="#2563EB")
            self.reliability_var.set("Sequence Quality: 0%")
            self.reliability_bar["value"] = 0
            self.conf_stab_var.set("DTW Distance: -  |  Margin: -")
            self.fuzzy_sets_var.set("Dynamic ISL Mode: DTW + Mamdani Fuzzy (ACCEPT / RETRY / REJECT)")
        elif mode == MODE_HYBRID:
            self.gesture_var.set("Hybrid Ready")
            self.decision_var.set("Hybrid ON: hold pose for Static, or move hand for Dynamic ISL")
            self.decision_badge.configure(bg="#1D4ED8")
            self.reliability_var.set("Reliability / Quality: 0.0%")
            self.reliability_bar["value"] = 0
            self.conf_stab_var.set("Confidence: 0.00  |  Stability: 0.00")
            self.fuzzy_sets_var.set("Hybrid Mode: Motion-gated Static RF + Dynamic DTW")
        else:
            self.gesture_var.set("---")
            self.decision_var.set("Static Recognition active")
            self.decision_badge.configure(bg="#64748B")
            self.reliability_var.set("Reliability: 0.0%")
            self.reliability_bar["value"] = 0
            self.conf_stab_var.set("Confidence: 0.00  |  Stability: 0.00")
            self.fuzzy_sets_var.set("Membership -> Conf: -  |  Stab: -")

    def start_dynamic_recording(self) -> None:
        if self.mode_var.get() != MODE_DYNAMIC or self.dynamic_recognizer is None:
            return
        if not self.camera_running:
            messagebox.showinfo("Camera Inactive", "Start the camera before recording a dynamic ISL gesture.")
            return
        with self._mode_lock:
            self.dynamic_recognizer.start_recording()
        self._sync_mode_controls()
        self.gesture_var.set("Recording...")
        self.decision_var.set("Perform ISL gesture, then click 'Stop Recording'")
        self.decision_badge.configure(bg="#DC2626")

    def stop_dynamic_recording(self) -> None:
        if self.mode_var.get() != MODE_DYNAMIC or self.dynamic_recognizer is None:
            return
        with self._mode_lock:
            if not self.dynamic_recognizer.recording:
                return
            dyn_res = self.dynamic_recognizer.stop_and_classify()
        self._sync_mode_controls()
        self._apply_dynamic_result(dyn_res)

    def reload_dynamic_templates(self) -> None:
        if self.dynamic_recognizer is None:
            return
        with self._mode_lock:
            total = self.dynamic_recognizer.reload_templates()
        self._refresh_model_status_banner()
        self.decision_var.set(f"Loaded {total} dynamic ISL templates")

    def _apply_dynamic_result(self, dyn_res: DynamicRecognitionResult) -> None:
        self.gesture_var.set(dyn_res.predicted_word)
        self.decision_var.set(f"{dyn_res.fuzzy_decision}: {dyn_res.status_message}")
        self.reliability_var.set(
            f"Sequence Quality: {dyn_res.quality.quality_score * 100:.0f}%  (Fuzzy Score: {dyn_res.fuzzy_score:.1f})"
        )
        self.reliability_bar["value"] = dyn_res.fuzzy_score
        dist_str = f"{dyn_res.dtw_distance:.3f}" if np.isfinite(dyn_res.dtw_distance) else "inf"
        marg_str = f"{dyn_res.margin:.3f}" if np.isfinite(dyn_res.margin) else "-"
        self.conf_stab_var.set(
            f"DTW Distance: {dist_str} (Thresh: {dyn_res.threshold:.3f})  |  Margin: {marg_str}"
        )
        self.fuzzy_sets_var.set(
            f"Frames: {dyn_res.quality.valid_frames}/{dyn_res.quality.total_frames} valid  |  "
            f"Closest candidate: {dyn_res.best_candidate or '-'}  |  Time: {dyn_res.recognition_ms:.1f} ms"
        )

        if dyn_res.fuzzy_decision == DYNAMIC_ACCEPT:
            self.decision_badge.configure(bg="#15803D")
            if dyn_res.predicted_word != "UNKNOWN":
                added = self.sentence_builder.add_word(
                    dyn_res.predicted_word,
                    allow_consecutive_duplicate=False,
                    confidence=1.0,
                    stability=dyn_res.quality.quality_score,
                    reliability=dyn_res.fuzzy_score,
                )
                if added:
                    self._last_dynamic_word = dyn_res.predicted_word
                    self._refresh_sentence_widget(use_raw_tokens=(self._active_mode == MODE_DYNAMIC))
                    self._refresh_history()
                    if self.auto_speak_var.get():
                        self.speech_engine.speak(dyn_res.predicted_word)
        elif dyn_res.fuzzy_decision == DYNAMIC_RETRY:
            cand_label = f"{dyn_res.best_candidate} (Retry)" if dyn_res.best_candidate else "UNKNOWN"
            self.gesture_var.set(cand_label)
            self.decision_badge.configure(bg="#D97706")
        else:
            self.decision_badge.configure(bg="#B91C1C")

    # ---------------- Camera Background Worker & UI Polling ----------------
    @staticmethod
    def _open_capture(camera_index: int) -> cv2.VideoCapture:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()

        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start_camera(self) -> None:
        if self.camera_running:
            return
        if self.recognizer is None and self.dynamic_recognizer is None:
            self.camera_status_var.set("Camera: Disabled (no recognizer loaded)")
            return

        cap = self._open_capture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            self.cap = None
            self.camera_status_var.set(f"Camera: Unavailable (index {self.camera_index})")
            self.cam_toggle_btn.configure(text="Retry Camera")
            self.video_label.configure(
                image="",
                text=f"Webcam (index {self.camera_index}) could not be opened.\n"
                     "Check camera permissions or disconnect other apps, then click 'Retry Camera'.",
            )
            return

        self.cap = cap
        self._camera_stop_event.clear()
        self._pending_cam_error = None
        self.camera_running = True
        self.cam_toggle_btn.configure(text="Stop Camera")
        self.camera_status_var.set(f"Camera: Active (index {self.camera_index})")

        self._camera_thread = threading.Thread(target=self._camera_worker, daemon=True)
        self._camera_thread.start()

    def stop_camera(self) -> None:
        self.camera_running = False
        self._camera_stop_event.set()
        thread = self._camera_thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=1.5)
        self._camera_thread = None

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        with self._mode_lock:
            if self.recognizer is not None:
                self.recognizer.reset_temporal_state()
            if self.dynamic_recognizer is not None:
                self.dynamic_recognizer.cancel_recording()

        self._sync_mode_controls()
        self.camera_status_var.set("Camera: Paused")
        self.cam_toggle_btn.configure(text="Start Camera")

    def toggle_camera(self) -> None:
        if self.camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def _camera_worker(self) -> None:
        """Capture and run either Static or Dynamic ISL pipeline in background thread."""
        seq = 0
        failed_reads = 0
        fps_last_time = time.perf_counter()
        fps_count = 0
        current_fps = 0.0

        try:
            while not self._camera_stop_event.is_set():
                cap = self.cap
                if cap is None:
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    failed_reads += 1
                    if failed_reads >= 25:
                        self._pending_cam_error = "Camera: Stream lost (no frames received)"
                        break
                    time.sleep(0.015)
                    continue

                failed_reads = 0
                frame = cv2.flip(frame, 1)
                static_res: Optional[RecognitionFrameResult] = None
                dyn_hand = False

                with self._mode_lock:
                    mode = self._active_mode
                    if mode == MODE_HYBRID and self.recognizer is not None:
                        annotated, static_res, valid_hands, valid_handedness = self.recognizer.process_frame(
                            frame,
                            draw_landmarks=True,
                            return_all_landmarks=True,
                        )
                        frame_pts, frame_mask = extract_two_hand_frame(valid_hands, valid_handedness)
                        has_hand = bool(np.any(frame_mask))
                        hand_frame = (frame_pts, frame_mask) if has_hand else None
                        dyn_hand = has_hand
                        now_mono = time.monotonic()

                        if self.dynamic_recognizer is not None:
                            motion = DynamicGestureRecognizer._normalized_frame_motion(self._hybrid_prev_hand, hand_frame)
                            self._hybrid_prev_hand = hand_frame
                            self.dynamic_recognizer.process_hand_array(hand_frame, auto_capture=True)

                            auto_res = self.dynamic_recognizer.pop_auto_result()
                            if auto_res is not None and auto_res.fuzzy_decision == DYNAMIC_ACCEPT:
                                self._pending_dynamic_result = auto_res
                                self._hybrid_suppress_static_until = now_mono + 1.1
                                self.recognizer.reset_temporal_state()
                                static_res.word_committed = None

                            if motion >= 0.028:
                                self._hybrid_motion_frames += 1
                                if self._hybrid_motion_frames >= 3:
                                    self.recognizer.reset_temporal_state()
                            else:
                                self._hybrid_motion_frames = 0

                            if self._hybrid_motion_frames >= 2 or now_mono < self._hybrid_suppress_static_until:
                                static_res.word_committed = None

                            if self.dynamic_recognizer.recording and self._hybrid_motion_frames >= 2:
                                cv2.circle(annotated, (24, 24), 8, (29, 78, 216), -1)
                                cv2.putText(
                                    annotated,
                                    f"HYBRID REC ({self.dynamic_recognizer.recorded_frame_count})",
                                    (38, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (29, 78, 216),
                                    2,
                                )
                    elif mode == MODE_DYNAMIC and self.dynamic_recognizer is not None:
                        annotated, dyn_hand = self.dynamic_recognizer.process_frame(
                            frame,
                            draw_landmarks=True,
                            auto_capture=self._auto_capture_dynamic,
                        )
                        auto_res = self.dynamic_recognizer.pop_auto_result()
                        if auto_res is not None:
                            self._pending_dynamic_result = auto_res
                        elif self.dynamic_recognizer.recording:
                            cv2.circle(annotated, (24, 24), 9, (0, 0, 255), -1)
                            cv2.putText(
                                annotated,
                                f"REC ({self.dynamic_recognizer.recorded_frame_count}/{MAX_RECORDING_FRAMES})",
                                (40, 31),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 0, 255),
                                2,
                            )
                        if (
                            not self._auto_capture_dynamic
                            and self.dynamic_recognizer.recording
                            and self.dynamic_recognizer.recorded_frame_count >= MAX_RECORDING_FRAMES
                        ):
                            self._pending_dynamic_result = self.dynamic_recognizer.stop_and_classify()
                    elif self.recognizer is not None:
                        annotated, static_res = self.recognizer.process_frame(frame, draw_landmarks=True)
                    else:
                        annotated = frame

                h, w = annotated.shape[:2]
                scale = min(self.PREVIEW_WIDTH / max(1, w), self.PREVIEW_HEIGHT / max(1, h), 1.0)
                if scale < 1.0:
                    annotated = cv2.resize(
                        annotated,
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        interpolation=cv2.INTER_LINEAR,
                    )
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                fps_count += 1
                now = time.perf_counter()
                if (now - fps_last_time) >= 1.0:
                    current_fps = fps_count / (now - fps_last_time)
                    fps_count = 0
                    fps_last_time = now

                seq += 1
                with self._frame_lock:
                    self._latest_packet = (seq, rgb, mode, static_res, dyn_hand, current_fps)

                time.sleep(0.002)
        except Exception as exc:
            self._pending_cam_error = f"Camera error: {exc}"
        finally:
            self.camera_running = False

    def _poll_ui(self) -> None:
        """Main-thread UI refresh loop polling latest inference packet and TTS state."""
        try:
            if self._pending_cam_error is not None:
                err_msg = self._pending_cam_error
                self._pending_cam_error = None
                self.stop_camera()
                self.camera_status_var.set(err_msg)

            if self._pending_dynamic_result is not None:
                dyn_res = self._pending_dynamic_result
                self._pending_dynamic_result = None
                self._sync_mode_controls()
                self._apply_dynamic_result(dyn_res)

            packet = None
            with self._frame_lock:
                if self._latest_packet is not None and self._latest_packet[0] != self._last_rendered_seq:
                    packet = self._latest_packet

            if packet is not None:
                seq, rgb, mode, static_res, dyn_hand, fps = packet
                self._last_rendered_seq = seq
                self._render_rgb_frame(rgb)

                if mode in (MODE_STATIC, MODE_HYBRID) and static_res is not None:
                    self._latest_result = static_res
                    if mode == MODE_STATIC or time.monotonic() >= self._hybrid_suppress_static_until:
                        self._update_recognition_panel(static_res)

                    if seq != self._last_handled_seq:
                        self._last_handled_seq = seq
                        self._total_inference_ms += static_res.inference_ms

                        if static_res.word_committed and self.auto_add_var.get():
                            added = self.sentence_builder.add_word(
                                static_res.word_committed,
                                confidence=static_res.confidence,
                                stability=static_res.stability,
                                reliability=static_res.reliability_score,
                            )
                            if added:
                                self._refresh_sentence_widget()
                                self._refresh_history()
                                if self.auto_speak_var.get():
                                    self.speech_engine.speak(static_res.word_committed)

                    if mode == MODE_HYBRID:
                        st = self.recognizer.stats if self.recognizer else {"frames": 0}
                        avg_ms = self._total_inference_ms / max(1, st["frames"])
                        self.stats_var.set(
                            f"Mode: Hybrid (Static + Dynamic ISL) | FPS: {fps:.1f} | "
                            f"Avg Latency: {avg_ms:.1f} ms | Words: {len(self.sentence_builder.words)}"
                        )
                    else:
                        self._update_stats_line(fps)
                elif mode == MODE_DYNAMIC:
                    rec_cnt = self.dynamic_recognizer.recorded_frame_count if self.dynamic_recognizer else 0
                    is_rec = bool(self.dynamic_recognizer and self.dynamic_recognizer.recording)
                    if is_rec:
                        self.gesture_var.set(f"Recording ({rec_cnt})")
                    self.stats_var.set(
                        f"Mode: Dynamic ISL | FPS: {fps:.1f} | Hand: {'Detected' if dyn_hand else 'None'} | "
                        f"Buffer: {rec_cnt} frames | Words: {len(self.sentence_builder.words)}"
                    )

            if not self.speech_engine.available:
                self.tts_status_var.set("TTS: Unavailable")
            elif self.speech_engine.last_error:
                self.tts_status_var.set(f"TTS Error: {self.speech_engine.last_error}")
            elif self.speech_engine.is_speaking:
                self.tts_status_var.set("TTS: Speaking...")
            elif self.tts_status_var.get() != "TTS: Stopped":
                self.tts_status_var.set("TTS: Ready (offline)")
        finally:
            self._after_id = self.root.after(self.UI_POLL_MS, self._poll_ui)

    def _render_rgb_frame(self, rgb: np.ndarray) -> None:
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=img)
        self._photo_image = photo
        self.video_label.configure(image=photo, text="")

    def _render_video_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._render_rgb_frame(rgb)

    def _update_recognition_panel(self, res: RecognitionFrameResult) -> None:
        self.gesture_var.set(res.display_label)
        self.decision_var.set(res.decision)
        self.reliability_var.set(f"Reliability: {res.reliability_score:.1f}%")
        self.reliability_bar["value"] = res.reliability_score
        self.conf_stab_var.set(f"Confidence: {res.confidence:.2f}  |  Stability: {res.stability:.2f}")

        if res.fuzzy_eval is not None:
            c_top = max(res.fuzzy_eval.confidence_memberships.items(), key=lambda kv: kv[1])
            s_top = max(res.fuzzy_eval.stability_memberships.items(), key=lambda kv: kv[1])
            self.fuzzy_sets_var.set(
                f"Membership -> Conf: {c_top[0]} ({c_top[1]:.2f})  |  Stab: {s_top[0]} ({s_top[1]:.2f})"
            )
        else:
            self.fuzzy_sets_var.set("Membership -> Conf: -  |  Stab: -")

        if res.decision == DECISION_ACCEPT:
            self.decision_badge.configure(bg="#15803D")
        elif res.decision == DECISION_WAIT:
            self.decision_badge.configure(bg="#D97706")
        else:
            self.decision_badge.configure(bg="#B91C1C")

    def _update_stats_line(self, fps: float = 0.0) -> None:
        if self.recognizer is None:
            return
        st = self.recognizer.stats
        avg_ms = self._total_inference_ms / max(1, st["frames"])
        self.stats_var.set(
            f"Mode: Static | Frames: {st['frames']} | FPS: {fps:.1f} | "
            f"Avg Latency: {avg_ms:.1f} ms | "
            f"Accept/Wait/Reject: {st['accepted']}/{st['waited']}/{st['rejected']} | "
            f"Words: {len(self.sentence_builder.words)}"
        )

    # ---------------- Sentence & Speech Actions ----------------
    def _on_sentence_edited(self, _event=None) -> None:
        if self._suppress_text_sync:
            return
        text = self.sentence_text.get("1.0", tk.END)
        self.sentence_builder.set_text(text)

    def _refresh_sentence_widget(self, use_raw_tokens: bool = False) -> None:
        self._suppress_text_sync = True
        try:
            self.sentence_text.delete("1.0", tk.END)
            if use_raw_tokens:
                # Keep Dynamic ISL output as isolated words without applying static phrase rules
                self.sentence_text.insert("1.0", " ".join(self.sentence_builder.words))
            else:
                self.sentence_text.insert("1.0", self.sentence_builder.get_sentence())
        finally:
            self._suppress_text_sync = False

    def _refresh_history(self) -> None:
        self.history_list.delete(0, tk.END)
        for entry in self.sentence_builder.get_history():
            self.history_list.insert(
                tk.END,
                f"[{entry.timestamp}]  {entry.word:<12} | "
                f"Conf: {entry.confidence:.2f} | Stab: {entry.stability:.2f} | Rel: {entry.reliability:.1f}%",
            )

    def add_current_word(self) -> None:
        if self._active_mode not in (MODE_STATIC, MODE_HYBRID) or self._latest_result is None or not self._latest_result.hand_detected:
            return
        res = self._latest_result
        if res.raw_label is None or res.decision == DECISION_REJECT:
            return
        word = GestureRecognizer.format_label(res.raw_label)
        if self.sentence_builder.add_word(
            word,
            allow_consecutive_duplicate=True,
            confidence=res.confidence,
            stability=res.stability,
            reliability=res.reliability_score,
        ):
            self._refresh_sentence_widget()
            self._refresh_history()
            self._update_stats_line()
            if self.auto_speak_var.get():
                self.speech_engine.speak(word)

    def _on_toggle_grammar(self) -> None:
        self.sentence_builder.smart_grammar = bool(self.smart_grammar_var.get())
        self._refresh_sentence_widget()

    def remove_last_word(self) -> None:
        self.sentence_builder.remove_last_word()
        self._refresh_sentence_widget(use_raw_tokens=(self._active_mode == MODE_DYNAMIC))
        self._update_stats_line()

    def clear_sentence(self) -> None:
        self.sentence_builder.clear()
        self._last_dynamic_word = None
        self._refresh_sentence_widget()
        self._update_stats_line()

    def speak_sentence(self) -> None:
        text = self.sentence_text.get("1.0", tk.END).strip()
        if not text:
            self.tts_status_var.set("TTS: Nothing to speak")
            return

        if not self.speech_engine.available:
            messagebox.showwarning("TTS Unavailable", self.speech_engine.last_error or "TTS engine is unavailable.")
            return

        self.tts_status_var.set("TTS: Speaking...")
        if not self.speech_engine.speak(text):
            self.tts_status_var.set("TTS: Could not start speech")

    def stop_speech(self) -> None:
        self.speech_engine.stop()
        self.tts_status_var.set("TTS: Stopped")

    def on_close(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.stop_camera()
        self.speech_engine.shutdown()
        if self.recognizer is not None:
            self.recognizer.close()
        if self.dynamic_recognizer is not None:
            self.dynamic_recognizer.close()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the SignBridge Desktop Application.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to trained static model.p")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--mode", choices=[MODE_STATIC, MODE_DYNAMIC, MODE_HYBRID], default=MODE_STATIC, help="Initial mode")
    args = parser.parse_args()

    root = tk.Tk()
    app = SignBridgeApp(root, model_path=args.model_path, camera_index=args.camera, initial_mode=args.mode)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.on_close()


if __name__ == "__main__":
    main()
