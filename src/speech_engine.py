"""
Offline Text-to-Speech (TTS) engine wrapper for SignBridge.

On Windows, uses SAPI5 directly via `win32com.client` (installed with pyttsx3)
in a single persistent COM-initialized worker thread with async Speak + purge-stop.
This avoids the pyttsx3 2.99 SAPI5Driver bugs (silent 2nd call and comtypes
event-sink teardown crashes under Tkinter). Falls back to `pyttsx3` on other OSes.
"""

from __future__ import annotations

import queue
import sys
import threading
from typing import Callable, Optional, Tuple

_QueueItem = Optional[
    Tuple[
        str,
        Optional[Callable[[], None]],
        Optional[Callable[[], None]],
        Optional[Callable[[str], None]],
    ]
]


class SpeechEngine:
    """Thread-safe offline TTS controller with non-blocking playback and stop()."""

    def __init__(self, rate: int = 165, volume: float = 1.0) -> None:
        self.rate = rate
        self.volume = volume
        self._queue: queue.Queue[_QueueItem] = queue.Queue()
        self._stop_event = threading.Event()
        self._speaking = False
        self._shutting_down = False
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()
        self._backend: Optional[str] = None
        self.available: bool = False
        self.last_error: Optional[str] = None

        if sys.platform == "win32":
            try:
                import pythoncom  # noqa: F401
                import win32com.client  # noqa: F401

                self._backend = "sapi5_win32"
                self.available = True
            except Exception:
                pass

        if not self.available:
            try:
                import pyttsx3  # noqa: F401

                self._backend = "pyttsx3"
                self.available = True
            except Exception as exc:
                self.available = False
                self.last_error = f"TTS unavailable: {exc}"

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def _ensure_worker(self) -> None:
        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._shutting_down = False
                self._worker = threading.Thread(target=self._worker_loop, daemon=True)
                self._worker.start()

    def _drain_pending(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    def speak(
        self,
        text: str,
        on_start: Optional[Callable[[], None]] = None,
        on_done: Optional[Callable[[], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        interrupt: bool = True,
    ) -> bool:
        """Queue `text` for non-blocking speech playback."""
        cleaned = text.strip()
        if not cleaned or not self.available:
            return False

        if interrupt:
            self._drain_pending()
            if self._speaking:
                self._stop_event.set()

        self.last_error = None
        self._ensure_worker()
        self._queue.put((cleaned, on_start, on_done, on_error))
        return True

    def stop(self) -> None:
        """Stop active playback immediately and clear queued utterances."""
        self._drain_pending()
        if self._speaking:
            self._stop_event.set()

    def shutdown(self) -> None:
        """Cleanly terminate the background TTS worker when closing the app."""
        self._shutting_down = True
        self.stop()
        worker = self._worker
        if worker is not None and worker.is_alive():
            self._queue.put(None)
            worker.join(timeout=1.5)

    def _sapi_rate(self) -> int:
        # Map WPM (~100..260) to SAPI5 Rate (-10..10), where 165 WPM ~ 0
        return max(-10, min(10, int(round((self.rate - 165) / 15.0))))

    def _worker_loop(self) -> None:
        if self._backend == "sapi5_win32":
            self._run_sapi5_win32_loop()
        else:
            self._run_pyttsx3_loop()

    def _run_sapi5_win32_loop(self) -> None:
        import pythoncom
        import win32com.client

        com_initialized = False
        voice = None
        try:
            pythoncom.CoInitialize()
            com_initialized = True
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voice.Rate = self._sapi_rate()
            voice.Volume = max(0, min(100, int(round(self.volume * 100))))

            while not self._shutting_down:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break

                text, on_start, on_done, on_error = item
                self._stop_event.clear()
                self._speaking = True
                try:
                    if on_start is not None:
                        on_start()
                    if not self._stop_event.is_set() and not self._shutting_down:
                        # SVSFlagsAsync = 1
                        voice.Speak(text, 1)
                        while not voice.WaitUntilDone(40):
                            if self._stop_event.is_set() or self._shutting_down:
                                # SVSFlagsAsync | SVSFPurgeBeforeSpeak = 3
                                voice.Speak("", 3)
                                voice.WaitUntilDone(300)
                                break
                except Exception as exc:
                    self.last_error = str(exc)
                    if on_error is not None:
                        on_error(str(exc))
                finally:
                    self._speaking = False
                    self._queue.task_done()
                    if on_done is not None:
                        on_done()
        except Exception as exc:
            self.last_error = str(exc)
            self._drain_with_error(str(exc))
        finally:
            if voice is not None:
                try:
                    voice.Speak("", 3)
                except Exception:
                    pass
                voice = None
            if com_initialized:
                try:
                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def _run_pyttsx3_loop(self) -> None:
        import pyttsx3

        while not self._shutting_down:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break

            text, on_start, on_done, on_error = item
            self._stop_event.clear()
            self._speaking = True
            engine = None
            try:
                if hasattr(pyttsx3, "_activeEngines"):
                    pyttsx3._activeEngines.clear()
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", self.volume)

                def _on_word(name: str, location: int, length: int, eng=engine) -> None:
                    if self._stop_event.is_set() or self._shutting_down:
                        eng.stop()

                engine.connect("started-word", _on_word)
                if on_start is not None:
                    on_start()
                if not self._stop_event.is_set() and not self._shutting_down:
                    engine.say(text)
                    engine.runAndWait()
            except Exception as exc:
                self.last_error = str(exc)
                if on_error is not None:
                    on_error(str(exc))
            finally:
                if engine is not None:
                    try:
                        engine.stop()
                    except Exception:
                        pass
                    engine = None
                self._speaking = False
                self._queue.task_done()
                if on_done is not None:
                    on_done()

    def _drain_with_error(self, msg: str) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                _, _, on_done, on_error = item
                if on_error is not None:
                    on_error(msg)
                if on_done is not None:
                    on_done()
            self._queue.task_done()
