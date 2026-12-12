"""Shared ASL landmark feature extraction, normalization, and augmentation.

Used identically during Kaggle/Colab training (from GISLR / ASL Alphabet data)
and live Windows webcam inference (from MediaPipe landmarks) so there is
no train/inference mismatch.
"""

from __future__ import annotations

import numpy as np

# Per-frame word-model landmarks:
#   0..20   : 21 left_hand landmarks
#   21..41  : 21 right_hand landmarks
#   42..47  : 6 upper-body pose joints (L/R shoulder, elbow, wrist)
#   48..63  : 16 key face landmarks (forehead, chin, nose, lips, mouth corners, eyebrows)
NUM_HAND_LANDMARKS = 21
NUM_HAND_FEATURES = NUM_HAND_LANDMARKS * 3  # 63 (single hand for A-Z)
POSE_INDICES = (11, 12, 13, 14, 15, 16)
FACE_INDICES = (
    10,   # 48: forehead center top
    152,  # 49: chin center
    4,    # 50: nose tip
    0,    # 51: upper lip outer center
    13,   # 52: upper lip inner center
    14,   # 53: lower lip inner center
    17,   # 54: lower lip outer center
    61,   # 55: right mouth corner
    291,  # 56: left mouth corner
    70,   # 57: right eyebrow outer
    105,  # 58: right eyebrow peak
    107,  # 59: right eyebrow inner
    300,  # 60: left eyebrow outer
    334,  # 61: left eyebrow peak
    336,  # 62: left eyebrow inner
    151,  # 63: glabella (between eyebrows)
)

# Symmetric landmark pairs inside the 64-landmark layout for horizontal mirror augmentation.
_MIRROR_POSE_PAIRS = ((42, 43), (44, 45), (46, 47))
_MIRROR_FACE_PAIRS = ((55, 56), (57, 60), (58, 61), (59, 62))

NUM_BASE_LANDMARKS = NUM_HAND_LANDMARKS * 2 + len(POSE_INDICES)  # 48 (v1)
NUM_LANDMARKS = NUM_BASE_LANDMARKS + len(FACE_INDICES)  # 64 (v2)
NUM_BASE_FEATURES = NUM_BASE_LANDMARKS * 3  # 144 (v1)
NUM_FEATURES = NUM_LANDMARKS * 3  # 192 (v2)
DEFAULT_SEQ_LEN = 32


def normalize_frame(landmarks_xyz: np.ndarray) -> np.ndarray:
    """Center and scale a single frame of shape (48, 3) or (64, 3)."""
    pts = np.asarray(landmarks_xyz, dtype=np.float32).copy()
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] not in (NUM_BASE_LANDMARKS, NUM_LANDMARKS):
        raise ValueError(
            f"Expected frame shape ({NUM_BASE_LANDMARKS}, 3) or ({NUM_LANDMARKS}, 3), got {pts.shape}"
        )

    valid_mask = ~np.isnan(pts).any(axis=1)
    if not np.any(valid_mask):
        return np.zeros_like(pts, dtype=np.float32)

    left_shoulder = pts[42]
    right_shoulder = pts[43]
    shoulders_valid = valid_mask[42] and valid_mask[43]

    if shoulders_valid:
        center = 0.5 * (left_shoulder + right_shoulder)
        scale = float(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]))
        if scale < 1e-4:
            scale = float(np.std(pts[valid_mask, :2]))
    else:
        center = np.mean(pts[valid_mask], axis=0)
        scale = float(np.std(pts[valid_mask, :2]))

    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1.0

    pts[valid_mask] = (pts[valid_mask] - center) / scale
    pts[~valid_mask] = 0.0
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(pts, -10.0, 10.0)


def normalize_single_hand(lms, width: float, height: float) -> np.ndarray:
    """Normalize 21 single-hand landmarks in pixel space so aspect ratio never stretches.

    Multiplies normalized MediaPipe coordinates by (width, height, width), centers
    at wrist (index 0), and scales by palm length (wrist -> middle MCP index 9).
    """
    pts = np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in lms[:NUM_HAND_LANDMARKS]],
        dtype=np.float32,
    )
    if pts.shape != (NUM_HAND_LANDMARKS, 3):
        raise ValueError(f"Expected 21 hand landmarks, got {pts.shape[0]}")

    pts -= pts[0].copy()
    palm_scale = float(np.linalg.norm(pts[9, :2]))
    if not np.isfinite(palm_scale) or palm_scale < 1e-4:
        palm_scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1))) or 1.0
    pts /= palm_scale
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(pts.reshape(NUM_HAND_FEATURES), -10.0, 10.0)


def resample_sequence(frames: np.ndarray, target_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    """Resample a (T, F) landmark sequence to fixed (target_len, F)."""
    seq = np.asarray(frames, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] not in (NUM_BASE_FEATURES, NUM_FEATURES):
        raise ValueError(
            f"Expected sequence shape (T, {NUM_BASE_FEATURES}) or (T, {NUM_FEATURES}), got {seq.shape}"
        )

    n_frames, n_cols = seq.shape
    if n_frames == 0:
        return np.zeros((target_len, n_cols), dtype=np.float32)
    if n_frames == 1:
        return np.repeat(seq, target_len, axis=0)
    if n_frames == target_len:
        return seq

    src_t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, n_cols), dtype=np.float32)
    for col in range(n_cols):
        out[:, col] = np.interp(dst_t, src_t, seq[:, col])
    return out


def extract_from_gislr_dataframe(
    df,
    target_len: int = DEFAULT_SEQ_LEN,
    include_face: bool = True,
) -> np.ndarray:
    """Convert one GISLR .parquet DataFrame into shape (target_len, 192 or 144)."""
    required_cols = {"frame", "type", "landmark_index", "x", "y", "z"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Parquet DataFrame missing required columns: {sorted(missing)}")

    n_landmarks = NUM_LANDMARKS if include_face else NUM_BASE_LANDMARKS
    n_features = n_landmarks * 3
    allowed_types = (
        ["left_hand", "right_hand", "pose", "face"]
        if include_face
        else ["left_hand", "right_hand", "pose"]
    )

    subset = df[df["type"].isin(allowed_types)]
    if subset.empty:
        return np.zeros((target_len, n_features), dtype=np.float32)

    pose_lookup = {pose_idx: 42 + i for i, pose_idx in enumerate(POSE_INDICES)}
    face_lookup = {face_idx: NUM_BASE_LANDMARKS + i for i, face_idx in enumerate(FACE_INDICES)}
    frame_ids = np.sort(subset["frame"].unique())
    frame_to_row = {int(fid): idx for idx, fid in enumerate(frame_ids)}

    raw = np.full((len(frame_ids), n_landmarks, 3), np.nan, dtype=np.float32)

    for row in subset.itertuples(index=False):
        t_idx = frame_to_row[int(row.frame)]
        lm_idx = int(row.landmark_index)
        if row.type == "left_hand" and 0 <= lm_idx < NUM_HAND_LANDMARKS:
            slot = lm_idx
        elif row.type == "right_hand" and 0 <= lm_idx < NUM_HAND_LANDMARKS:
            slot = NUM_HAND_LANDMARKS + lm_idx
        elif row.type == "pose" and lm_idx in pose_lookup:
            slot = pose_lookup[lm_idx]
        elif include_face and row.type == "face" and lm_idx in face_lookup:
            slot = face_lookup[lm_idx]
        else:
            continue
        raw[t_idx, slot, 0] = row.x
        raw[t_idx, slot, 1] = row.y
        raw[t_idx, slot, 2] = row.z

    hand_present = ~np.isnan(raw[:, :42, 0]).all(axis=1)
    if np.any(hand_present):
        raw = raw[hand_present]

    normed = np.stack([normalize_frame(frame_pts) for frame_pts in raw], axis=0)
    flat = normed.reshape(len(normed), n_features)
    return resample_sequence(flat, target_len=target_len)


def assign_hands_by_pose_wrist(detected_hands: list, pose) -> tuple[object | None, object | None]:
    """Pair 1-2 detected MediaPipe hand lists with pose left/right wrists (15, 16).

    Useful when MediaPipe's handedness classifier flips at unusual angles.
    Falls back cleanly if pose wrists are unavailable.
    """
    if not detected_hands or pose is None or len(pose) <= 16:
        return None, None

    lw = np.array([pose[15].x, pose[15].y], dtype=np.float32)
    rw = np.array([pose[16].x, pose[16].y], dtype=np.float32)

    if len(detected_hands) == 1:
        hand = detected_hands[0]
        hw = np.array([hand[0].x, hand[0].y], dtype=np.float32)
        if np.linalg.norm(hw - lw) <= np.linalg.norm(hw - rw):
            return hand, None
        return None, hand

    h0, h1 = detected_hands[0], detected_hands[1]
    hw0 = np.array([h0[0].x, h0[0].y], dtype=np.float32)
    hw1 = np.array([h1[0].x, h1[0].y], dtype=np.float32)
    cost_normal = np.linalg.norm(hw0 - lw) + np.linalg.norm(hw1 - rw)
    cost_swapped = np.linalg.norm(hw1 - lw) + np.linalg.norm(hw0 - rw)
    if cost_normal <= cost_swapped:
        return h0, h1
    return h1, h0


def landmarks_list_to_array(
    left_hand=None,
    right_hand=None,
    pose=None,
    face=None,
    include_face: bool = True,
) -> np.ndarray:
    """Pack MediaPipe landmarks from one webcam frame into (192,) or (144,)."""
    n_landmarks = NUM_LANDMARKS if include_face else NUM_BASE_LANDMARKS
    pts = np.full((n_landmarks, 3), np.nan, dtype=np.float32)

    if left_hand is not None:
        for i in range(min(NUM_HAND_LANDMARKS, len(left_hand))):
            lm = left_hand[i]
            pts[i] = (lm.x, lm.y, lm.z)

    if right_hand is not None:
        for i in range(min(NUM_HAND_LANDMARKS, len(right_hand))):
            lm = right_hand[i]
            pts[NUM_HAND_LANDMARKS + i] = (lm.x, lm.y, lm.z)

    if pose is not None:
        for out_i, pose_idx in enumerate(POSE_INDICES):
            if pose_idx < len(pose):
                lm = pose[pose_idx]
                pts[42 + out_i] = (lm.x, lm.y, lm.z)

    if include_face and face is not None:
        for out_i, face_idx in enumerate(FACE_INDICES):
            if face_idx < len(face):
                lm = face[face_idx]
                pts[NUM_BASE_LANDMARKS + out_i] = (lm.x, lm.y, lm.z)

    return normalize_frame(pts).reshape(n_landmarks * 3)


def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Strong landmark & temporal augmentation to reduce BiLSTM overfitting."""
    target_len, n_features = seq.shape
    n_landmarks = n_features // 3

    # 1. Temporal speed / crop jitter (50% chance)
    work = seq.copy()
    if target_len >= 8 and rng.random() < 0.5:
        crop_len = int(rng.integers(max(6, int(target_len * 0.75)), target_len + 1))
        start = int(rng.integers(0, target_len - crop_len + 1))
        work = resample_sequence(work[start : start + crop_len], target_len=target_len)

    pts = work.reshape(target_len, n_landmarks, 3)

    # 2. Horizontal mirror flip (50% chance): invert x and swap left/right slots
    if rng.random() < 0.5:
        nonzero = np.any(pts != 0.0, axis=2)
        pts[..., 0] = np.where(nonzero, -pts[..., 0], 0.0)
        left_copy = pts[:, :NUM_HAND_LANDMARKS, :].copy()
        pts[:, :NUM_HAND_LANDMARKS, :] = pts[:, NUM_HAND_LANDMARKS:42, :]
        pts[:, NUM_HAND_LANDMARKS:42, :] = left_copy
        for a, b in _MIRROR_POSE_PAIRS:
            tmp = pts[:, a, :].copy()
            pts[:, a, :] = pts[:, b, :]
            pts[:, b, :] = tmp
        if n_landmarks == NUM_LANDMARKS:
            for a, b in _MIRROR_FACE_PAIRS:
                tmp = pts[:, a, :].copy()
                pts[:, a, :] = pts[:, b, :]
                pts[:, b, :] = tmp

    nonzero = np.any(pts != 0.0, axis=2)

    # 3. Scale & translation shift jitter
    scale = float(rng.uniform(0.88, 1.12))
    pts[nonzero] *= scale
    shift = rng.normal(0.0, 0.03, size=(1, 1, 3)).astype(np.float32)
    pts[nonzero] += shift.repeat(target_len, axis=0).repeat(n_landmarks, axis=1)[nonzero]

    # 4. 2D rotation (+/- 10 degrees)
    angle = float(rng.uniform(-0.18, 0.18))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    x = pts[..., 0].copy()
    y = pts[..., 1].copy()
    pts[..., 0] = np.where(nonzero, x * cos_a - y * sin_a, 0.0)
    pts[..., 1] = np.where(nonzero, x * sin_a + y * cos_a, 0.0)

    # 5. Sensor noise + occasional frame dropout (up to 10% frames)
    noise = rng.normal(0.0, 0.015, size=pts.shape).astype(np.float32)
    pts[nonzero] += noise[nonzero]

    if rng.random() < 0.35:
        drop_mask = rng.random(target_len) < 0.08
        pts[drop_mask] = 0.0

    return pts.reshape(target_len, n_features)
