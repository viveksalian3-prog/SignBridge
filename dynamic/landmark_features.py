"""
Temporal landmark feature extraction for Dynamic ISL Gesture Recognition.

Supports both single-handed and two-handed dynamic Indian Sign Language (ISL) signs:
  - Accepts MediaPipe detections with up to 2 hands `(2, 21, 3)` + `(2,)` valid mask
  - Remains backward compatible with single-hand `(T, 21, 3)` recordings
  - Extracts 172 temporal features per valid frame:
      * Primary hand (84D): 63 wrist-rel scale-norm (x,y,z) + 3 wrist path + 3 wrist vel + 15 fingertip vel
      * Secondary hand (84D): same representation when present (zeros when 1-handed)
      * Inter-hand relation (4D): normalized (dx, dy, dz) and Euclidean distance between wrists
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


NUM_LANDMARKS = 21
MAX_HANDS = 2
RAW_COORDS_PER_FRAME = NUM_LANDMARKS * 3  # 63 (x, y, z)
SINGLE_HAND_FEATURE_DIM = 84
INTER_HAND_FEATURE_DIM = 4
DYNAMIC_FEATURE_DIM = SINGLE_HAND_FEATURE_DIM * MAX_HANDS + INTER_HAND_FEATURE_DIM  # 172

FINGERTIP_INDICES = (4, 8, 12, 16, 20)


@dataclass(frozen=True)
class SequenceQuality:
    """Quality summary of a recorded dynamic gesture sequence."""

    total_frames: int
    valid_frames: int
    missing_ratio: float
    longest_gap: int
    motion_energy: float
    quality_score: float


def landmarks_to_array(hand_landmarks: Any) -> np.ndarray:
    """Convert one MediaPipe `hand_landmarks` object into a `(21, 3)` float32 array."""
    arr = np.empty((NUM_LANDMARKS, 3), dtype=np.float32)
    for idx, lm in enumerate(hand_landmarks.landmark):
        arr[idx, 0] = lm.x
        arr[idx, 1] = lm.y
        arr[idx, 2] = lm.z
    return arr


def extract_two_hand_frame(
    multi_hand_landmarks: Optional[Sequence[Any]],
    multi_handedness: Optional[Sequence[Any]] = None,
    min_confidence: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert MediaPipe `multi_hand_landmarks` (0, 1, or 2 hands) into:
      - `frame_pts`: `(2, 21, 3)` float32 array (slot 0: Left / left-side, slot 1: Right / right-side)
      - `frame_mask`: `(2,)` bool array indicating which hand slots are valid
    """
    frame_pts = np.zeros((MAX_HANDS, NUM_LANDMARKS, 3), dtype=np.float32)
    frame_mask = np.zeros((MAX_HANDS,), dtype=bool)
    if not multi_hand_landmarks:
        return frame_pts, frame_mask

    candidates: List[Tuple[Optional[str], float, np.ndarray]] = []
    handedness_list = multi_handedness or []
    for idx, hand_lm in enumerate(multi_hand_landmarks):
        label: Optional[str] = None
        if idx < len(handedness_list) and handedness_list[idx].classification:
            cls = handedness_list[idx].classification[0]
            if float(cls.score) < min_confidence:
                continue
            label = str(cls.label)
        arr = landmarks_to_array(hand_lm)
        candidates.append((label, float(arr[0, 0]), arr))

    if not candidates:
        return frame_pts, frame_mask

    if len(candidates) == 1:
        lbl, _, arr = candidates[0]
        slot = 1 if lbl == "Right" else 0
        frame_pts[slot] = arr
        frame_mask[slot] = True
        return frame_pts, frame_mask

    # Two hands detected: assign Left -> slot 0, Right -> slot 1; fallback to wrist X order
    left_cand = [c for c in candidates if c[0] == "Left"]
    right_cand = [c for c in candidates if c[0] == "Right"]
    if len(left_cand) == 1 and len(right_cand) == 1:
        frame_pts[0], frame_mask[0] = left_cand[0][2], True
        frame_pts[1], frame_mask[1] = right_cand[0][2], True
    else:
        candidates.sort(key=lambda item: item[1])
        frame_pts[0], frame_mask[0] = candidates[0][2], True
        frame_pts[1], frame_mask[1] = candidates[1][2], True
    return frame_pts, frame_mask


def _coerce_two_hand_sequence(
    landmarks_seq: Sequence[Any] | np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize input sequence formats into `(T, 2, 21, 3)` + `(T, 2)` bool mask.
    Supports legacy `(T, 21, 3)` / `(T,)` and new `(T, 2, 21, 3)` / `(T, 2)` formats.
    """
    if isinstance(landmarks_seq, np.ndarray):
        arr = landmarks_seq.astype(np.float32, copy=False)
        if arr.ndim == 3 and arr.shape[1:] == (NUM_LANDMARKS, 3):
            t = len(arr)
            out = np.zeros((t, MAX_HANDS, NUM_LANDMARKS, 3), dtype=np.float32)
            out[:, 0] = arr
            mask = np.zeros((t, MAX_HANDS), dtype=bool)
            if valid_mask is None:
                mask[:, 0] = ~np.isnan(arr).any(axis=(1, 2))
            else:
                mask[:, 0] = np.asarray(valid_mask, dtype=bool)
            return out, mask

        if arr.ndim == 4 and arr.shape[1:] == (MAX_HANDS, NUM_LANDMARKS, 3):
            t = len(arr)
            if valid_mask is None:
                mask = ~np.isnan(arr).any(axis=(2, 3))
            else:
                mask_in = np.asarray(valid_mask, dtype=bool)
                mask = mask_in[:, None].repeat(2, axis=1) if mask_in.ndim == 1 else mask_in
            return arr, mask

        raise ValueError(f"Unsupported landmarks_seq array shape: {arr.shape}")

    # List of frames: each element can be None, (21, 3), or (pts_2x21x3, mask_2)
    t = len(landmarks_seq)
    out = np.zeros((t, MAX_HANDS, NUM_LANDMARKS, 3), dtype=np.float32)
    mask = np.zeros((t, MAX_HANDS), dtype=bool)
    for idx, item in enumerate(landmarks_seq):
        if item is None:
            continue
        if isinstance(item, tuple) and len(item) == 2:
            pts, m = item
            out[idx] = pts
            mask[idx] = m
        else:
            arr_item = np.asarray(item, dtype=np.float32)
            if arr_item.shape == (NUM_LANDMARKS, 3):
                out[idx, 0] = arr_item
                mask[idx, 0] = True
            elif arr_item.shape == (MAX_HANDS, NUM_LANDMARKS, 3):
                out[idx] = arr_item
                mask[idx] = np.any(np.abs(arr_item) > 1e-9, axis=(1, 2))
    return out, mask


def _canonicalize_single_vs_two_hand(
    seq: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    If a recording is effectively single-handed (only 1 hand ever appears at a time,
    possibly in slot 1 if Right hand was used), place active frames into slot 0 so
    single-handed signs match regardless of Left vs Right hand choice.
    """
    both_count = int(np.sum(mask[:, 0] & mask[:, 1]))
    s0_count = int(np.sum(mask[:, 0]))
    s1_count = int(np.sum(mask[:, 1]))
    if both_count == 0 and s1_count > 0 and s0_count == 0:
        out = seq.copy()
        out_m = mask.copy()
        out[:, 0] = seq[:, 1]
        out[:, 1] = 0.0
        out_m[:, 0] = mask[:, 1]
        out_m[:, 1] = False
        return out, out_m
    return seq, mask


def _interpolate_short_gaps_slot(
    slot_seq: np.ndarray,
    slot_mask: np.ndarray,
    max_gap: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    seq = slot_seq.astype(np.float32, copy=True)
    mask = slot_mask.astype(bool, copy=True)
    n_frames = len(mask)

    i = 0
    while i < n_frames:
        if mask[i]:
            i += 1
            continue
        start = i
        while i < n_frames and not mask[i]:
            i += 1
        end = i
        gap_len = end - start
        if start > 0 and end < n_frames and gap_len <= max_gap:
            p_start = seq[start - 1]
            p_end = seq[end]
            for step in range(1, gap_len + 1):
                alpha = step / float(gap_len + 1)
                seq[start + step - 1] = (1.0 - alpha) * p_start + alpha * p_end
                mask[start + step - 1] = True

    return seq, mask


def _extract_single_slot_features(
    slot_pts: np.ndarray,
    slot_valid: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Extract 84D normalized shape + trajectory + velocity features for one hand slot."""
    t_len = len(slot_pts)
    feats = np.zeros((t_len, SINGLE_HAND_FEATURE_DIM), dtype=np.float32)
    valid_idx = np.where(slot_valid)[0]
    if len(valid_idx) < 2:
        return feats, 0.0

    valid_pts = slot_pts[valid_idx]
    wrist_pts = valid_pts[:, 0:1, :]
    rel_pts = valid_pts - wrist_pts
    radii = np.linalg.norm(rel_pts, axis=2).max(axis=1)
    scales = np.maximum(radii, 1e-5).astype(np.float32)[:, None, None]
    norm_shape = (rel_pts / scales).reshape(-1, RAW_COORDS_PER_FRAME)

    mean_scale = max(float(np.median(radii)), 1e-5)
    wrist_path = np.clip((valid_pts[:, 0, :] - valid_pts[0:1, 0, :]) / mean_scale, -3.0, 3.0)

    wrist_vel = np.zeros((len(valid_pts), 3), dtype=np.float32)
    wrist_vel[1:] = np.clip((valid_pts[1:, 0, :] - valid_pts[:-1, 0, :]) / mean_scale, -2.0, 2.0)

    tip_shape = norm_shape.reshape(-1, NUM_LANDMARKS, 3)[:, FINGERTIP_INDICES, :]
    tip_vel = np.zeros((len(valid_pts), len(FINGERTIP_INDICES) * 3), dtype=np.float32)
    tip_vel[1:] = np.clip((tip_shape[1:] - tip_shape[:-1]).reshape(-1, len(FINGERTIP_INDICES) * 3), -2.0, 2.0)

    feats[valid_idx] = np.concatenate([norm_shape, wrist_path, wrist_vel, tip_vel], axis=1).astype(np.float32)
    return feats, mean_scale


def compute_sequence_quality(
    landmarks_seq: Sequence[Any] | np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    min_valid_frames: int = 10,
) -> SequenceQuality:
    """
    Evaluate recording quality in [0.0, 1.0] across 1 or 2 hands:
      - Valid hand-detection coverage within the active gesture span
        (leading/trailing empty frames before hand entry/exit are trimmed)
      - Longest internal missing-hand gap
      - Minimum adequate frame count
      - Non-trivial motion energy across active hands
    """
    seq, mask = _coerce_two_hand_sequence(landmarks_seq, valid_mask)
    any_valid = mask[:, 0] | mask[:, 1]
    total_frames = int(len(any_valid))
    if total_frames == 0:
        return SequenceQuality(0, 0, 1.0, 0, 0.0, 0.0)

    valid_indices = np.where(any_valid)[0]
    valid_frames = int(len(valid_indices))
    if valid_frames < 2:
        return SequenceQuality(total_frames, valid_frames, 1.0, total_frames, 0.0, 0.0)

    active_mask = any_valid[int(valid_indices[0]) : int(valid_indices[-1]) + 1]
    missing_ratio = 1.0 - (float(np.sum(active_mask)) / float(len(active_mask)))

    longest_gap = 0
    cur_gap = 0
    for is_valid in active_mask:
        if not is_valid:
            cur_gap += 1
            if cur_gap > longest_gap:
                longest_gap = cur_gap
        else:
            cur_gap = 0

    # Measure motion energy across whichever slots are active
    energies: List[float] = []
    for slot in range(MAX_HANDS):
        s_valid = mask[:, slot]
        if int(np.sum(s_valid)) >= 2:
            v_pts = seq[s_valid, slot]
            w_rel = v_pts - v_pts[:, 0:1, :]
            radii = np.linalg.norm(w_rel, axis=2).max(axis=1)
            med_scale = max(float(np.median(radii)), 1e-4)
            w_disp = np.linalg.norm(np.diff(v_pts[:, 0, :], axis=0), axis=1) / med_scale
            t_disp = np.linalg.norm(np.diff(w_rel[:, FINGERTIP_INDICES, :], axis=0), axis=2).mean(axis=1) / med_scale
            energies.append(float(np.mean(w_disp + t_disp)))
    motion_energy = max(energies) if energies else 0.0

    coverage_score = float(np.clip(1.0 - missing_ratio * 1.3, 0.0, 1.0))
    length_score = float(np.clip(valid_frames / float(max(min_valid_frames, 12)), 0.0, 1.0))
    gap_penalty = float(np.clip(1.0 - max(0, longest_gap - 3) * 0.06, 0.35, 1.0))
    motion_score = float(np.clip(motion_energy / 0.03, 0.25, 1.0))

    quality_score = float(np.clip(coverage_score * length_score * gap_penalty * (0.7 + 0.3 * motion_score), 0.0, 1.0))
    return SequenceQuality(
        total_frames=total_frames,
        valid_frames=valid_frames,
        missing_ratio=missing_ratio,
        longest_gap=longest_gap,
        motion_energy=motion_energy,
        quality_score=quality_score,
    )


def extract_sequence_features(
    landmarks_seq: Sequence[Any] | np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    min_valid_frames: int = 10,
) -> Tuple[np.ndarray, SequenceQuality]:
    """
    Convert a 1-hand or 2-hand MediaPipe sequence into a `(T_valid, 172)` dynamic
    feature matrix + `SequenceQuality`.
    """
    seq, mask = _coerce_two_hand_sequence(landmarks_seq, valid_mask)
    seq, mask = _canonicalize_single_vs_two_hand(seq, mask)
    quality = compute_sequence_quality(seq, mask, min_valid_frames=min_valid_frames)
    if quality.valid_frames < 2:
        return np.empty((0, DYNAMIC_FEATURE_DIM), dtype=np.float32), quality

    seq0, mask0 = _interpolate_short_gaps_slot(seq[:, 0], mask[:, 0], max_gap=3)
    seq1, mask1 = _interpolate_short_gaps_slot(seq[:, 1], mask[:, 1], max_gap=3)

    any_valid = mask0 | mask1
    active_idx = np.where(any_valid)[0]
    if len(active_idx) < 2:
        return np.empty((0, DYNAMIC_FEATURE_DIM), dtype=np.float32), quality

    seq0 = seq0[active_idx]
    mask0 = mask0[active_idx]
    seq1 = seq1[active_idx]
    mask1 = mask1[active_idx]

    feats0, scale0 = _extract_single_slot_features(seq0, mask0)
    feats1, scale1 = _extract_single_slot_features(seq1, mask1)

    # Inter-hand spatial relationship (4D): normalized (wrist1 - wrist0) + distance
    t_v = len(active_idx)
    inter = np.zeros((t_v, INTER_HAND_FEATURE_DIM), dtype=np.float32)
    both = mask0 & mask1
    if np.any(both):
        ref_scale = max(scale0, scale1, 1e-4)
        diff = np.clip((seq1[both, 0, :] - seq0[both, 0, :]) / ref_scale, -4.0, 4.0)
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        inter[both] = np.concatenate([diff, dist], axis=1).astype(np.float32)

    features = np.concatenate([feats0, feats1, inter], axis=1).astype(np.float32)
    return features, quality
