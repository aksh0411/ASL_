# Next-Step Roadmap: Scaling to 100 ASL Words + 26 Alphabets (`A–Z`)

This document lays out the exact step-by-step plan to upgrade `aslTEST` from the current **18-word baseline** to **100 moving ASL words + all 26 ASL alphabet letters (`A–Z`)**, trained on Kaggle and connected to your local **Ollama (`llama3.2:3b`)** sentence rewriter.

---

## Why Use Two Specialized Models Instead of One Mixed Model?

| Model | Dataset on Kaggle | Landmarks Used | Architecture | Role in `webcam_app.py` |
| :--- | :--- | :--- | :--- | :--- |
| **1. Word Model** (`sign_model.pt`) | `asl-signs` (Google Isolated Sign Language Recognition) | **64 landmarks** (`192` features × `32` frames: hands + pose + face) | Conv1D + Bidirectional LSTM | Recognizes **100 moving ASL words** |
| **2. Alphabet Model** (`alphabet_model.pt`) | `grassknoted/asl-alphabet` (ASL Alphabet images) | **21 hand landmarks** (`63` features, pixel-scaled & wrist-centered) | PyTorch Residual MLP | Fingerspells **`A–Z`** for names or words not in the 100-word list |

### Rollout Philosophy: Ship Words First, Then Add Spelling
Pressing `Tab` mid-sentence feels clunky in daily conversation, and holding a still letter for several frames makes spelling slow. The practical order is:
1. **Verify L/R Hands on Your 18-Word Model First (Done):** `webcam_app.py` maps `[R]` / `[L]` cleanly (`effective_swap = mirror_input ^ manual_swap`, plus optional `--wrist-match`), runs MediaPipe `VIDEO` mode, smooths probabilities (`--smooth 3`), and filters ambiguous frames (`--min-margin 0.12`).
2. **Ship 100 Words Next:** Keep the **Conv1D + BiLSTM** (`sign_model.pt`) so `webcam_app.py` stays compatible, while upgrading `augment_sequence` (50% mirror L↔R flip across hands/pose/face, 50% temporal speed/crop jitter, scale/shift/rotation, and frame dropout) + `weight_decay=2e-2` to reduce overfitting. *(Future v3 ideas: recording local `_no_sign` idle clips or upgrading to a 1D-CNN + Transformer.)*
3. **Add `A–Z` Spelling (`Tab`) as Phase 2:** Useful as an explicit fallback for names or rare words outside the 100-word list.

*(Honest caveats: In `grassknoted/asl-alphabet`, images are sequential burst shots from one room, so random split scores look artificially high—always verify on your own webcam photos. Also `100` words on unseen Kaggle signers is harder than `18` words—expect ~60–72% unseen-signer test accuracy vs `78.7%` on 18 words.)*

---

## Phase 1 — Train the 100-Word + Face Model on Kaggle

### Already synced in `train_asl_kaggle.ipynb` (matches Part A below):
1. `TOP_N_SIGNS = 100` (`PRIORITY_SIGNS` keeps all 18 baseline words + top 82 most-populated signs).
2. **192-feature** pipeline (`21` left hand + `21` right hand + `6` pose + `16` face/chin/mouth/eyebrow landmarks).
3. **Stronger augmentation & capacity:** `HIDDEN_DIM = 256`, `EPOCHS = 55`, `DROPOUT = 0.30`, `weight_decay = 2e-2`, mirror L↔R flip, temporal crop/speed jitter, and frame dropout.
4. Cache path: `/kaggle/working/cached_features_100c_192f.npz`.

### How to run on Kaggle:
1. Open [Google - Isolated Sign Language Recognition (`asl-signs`)](https://www.kaggle.com/competitions/google-isolated-sign-language-recognition) and ensure competition rules are accepted.
2. Create/open a Kaggle Notebook → **File → Import Notebook** → upload `aslTEST/train_asl_kaggle.ipynb` (or paste Part A Cells 1–7).
3. Right sidebar:
   - **`+ Add Input` → `Competitions` → `asl-signs`**
   - **Accelerator → `GPU T4 x2`** (or `P100`)
4. Click **`Save Version` → `Save & Run All (Commit)`**.
   - Extraction of ~40,000 parquet clips (100 classes) takes ~8–12 minutes; 55 epochs of training takes ~4–6 minutes.
5. From the saved version's **Output** tab, download `asl_outputs.zip` (`sign_model.pt`, `labels.json`, `training_curves.png`, `confusion_matrix.png`).

---

## Phase 2 — Train the 26-Letter ASL Alphabet Model on Kaggle

### Already created in `train_alphabet_kaggle.ipynb` (matches Part B below):
1. **Attach dataset:** `grassknoted/asl-alphabet`.
2. **Pixel-space MediaPipe 21-hand landmarks (`63` dims):**
   - Multiplies `lm.x * width`, `lm.y * height`, `lm.z * width` before wrist-centering & palm-scaling so square `200×200` training images and `3:4` webcam crops match without stretching.
3. **Train `AlphabetMLP` with L/R flip augmentation:**
   - 50% horizontal flip (`pts[:, 0] *= -1.0`) + scale/rotation/noise so left-handed and mirrored webcam views work cleanly.
   - **Honest evaluation warning:** Random-split accuracy on `asl-alphabet` bursts is optimistic; test live on your webcam once downloaded.
4. **Export from Kaggle Output:** `alphabet_outputs.zip` (`alphabet_model.pt`, `alphabet_labels.json`, `alphabet_training_curves.png`, `alphabet_confusion_matrix.png`).

---

## Phase 3 — Local Windows App (`webcam_app.py`) — Already Ready!

`asl_features.py`, `asl_model.py`, and `webcam_app.py` are already updated:
- **`asl_features.py`:** Includes `normalize_single_hand(lms, width, height)`, `assign_hands_by_pose_wrist(...)`, and upgraded `augment_sequence(...)`.
- **`asl_model.py`:** Includes `AlphabetMLP` + `save_alphabet_checkpoint` / `load_alphabet_checkpoint`.
- **`webcam_app.py`:** Works immediately with `sign_model.pt` alone, and automatically enables **`Tab`** (`WORDS` ↔ `SPELL (A-Z)`) as soon as `aslTEST/model/alphabet_model.pt` is placed in `model/`.

---

## Summary Checklist (Order of Execution)
1. [x] Verify `[R]` / `[L]` hands and FPS on the current 18-word model (`webcam_app.py`).
2. [ ] **Kaggle Notebook #1 (100 Words):** Import `train_asl_kaggle.ipynb` (or paste **Part A Cells 1–7**) → attach Competition `asl-signs` → **Save & Run All (Commit)** → download `asl_outputs.zip`.
3. [ ] **Kaggle Notebook #2 (26 Alphabets `A–Z`):** Import `train_alphabet_kaggle.ipynb` (or paste **Part B Cells 1–4**) → attach Dataset `grassknoted/asl-alphabet` → turn **Internet ON** → **Save & Run All (Commit)** → download `alphabet_outputs.zip`.
4. [ ] **Unzip into your Windows `aslTEST/` folder** using the exact file placement table below.
5. [ ] Test live on Windows (`.\.venv\Scripts\python.exe webcam_app.py`) with Ollama `llama3.2:3b`, record `assets/demo.gif`, and push to GitHub.

---

## Exact File Placement Map (Kaggle → Laptop → GitHub)

### 1. What Goes Into Kaggle (Upload / Paste)
| Kaggle Notebook | What You Put Inside It | Dataset to Attach (`+ Add Input`) | Required Settings | Extra `.py` Files Needed? |
| :--- | :--- | :--- | :--- | :--- |
| **Notebook #1** *(e.g. `asl-100-words`)* | Import `aslTEST/train_asl_kaggle.ipynb` **OR** paste **Part A Cells 1–7** below | **Competitions** → `Google - Isolated Sign Language Recognition` (`asl-signs`) *(accept competition rules first)* | Accelerator: **GPU T4 x2** (or P100) | **None** — self-contained |
| **Notebook #2** *(e.g. `asl-alphabet-26`)* | Import `aslTEST/train_alphabet_kaggle.ipynb` **OR** paste **Part B Cells 1–4** below | **Datasets** → `grassknoted/asl-alphabet` *(NOT `asl-signs`)* | Accelerator: **GPU T4 x2**, **Internet: ON** | **None** — self-contained |

---

### 2. What You Download From Kaggle → Exact Windows Path (`c:\Users\aksh7\Documents\personal_llm\aslTEST\`)

| Downloaded From | File Name Inside Zip | Put It Here on Your Windows Laptop | Replaces Old File? |
| :--- | :--- | :--- | :--- |
| `asl_outputs.zip` (Notebook #1) | `sign_model.pt` | `aslTEST\model\sign_model.pt` | Yes (replaces 18-word v1 model) |
| `asl_outputs.zip` (Notebook #1) | `labels.json` | `aslTEST\model\labels.json` | Yes (replaces 18-word labels) |
| `asl_outputs.zip` (Notebook #1) | `training_curves.png` | `aslTEST\assets\training_curves.png` | Yes |
| `asl_outputs.zip` (Notebook #1) | `confusion_matrix.png` | `aslTEST\assets\confusion_matrix.png` | Yes |
| `alphabet_outputs.zip` (Notebook #2) | `alphabet_model.pt` | `aslTEST\model\alphabet_model.pt` | New file |
| `alphabet_outputs.zip` (Notebook #2) | `alphabet_labels.json` | `aslTEST\model\alphabet_labels.json` | New file |
| `alphabet_outputs.zip` (Notebook #2) | `alphabet_training_curves.png` | `aslTEST\assets\alphabet_training_curves.png` | New file |
| `alphabet_outputs.zip` (Notebook #2) | `alphabet_confusion_matrix.png` | `aslTEST\assets\alphabet_confusion_matrix.png` | New file |

**Leave these on Kaggle (do NOT download into `aslTEST/`):**
- `cached_features_100c_192f.npz` and `alphabet_landmarks_26c_63f.npz` (huge Kaggle caches, only for re-running training on Kaggle)
- `/kaggle/working/hand_landmarker.task` (your Windows folder already has its own `.task` files inside `aslTEST\model\mediapipe_tasks\`)

---

### 3. What Gets Uploaded to GitHub (`aslTEST/` Repo)

| Category | Exact Files | Action for GitHub |
| :--- | :--- | :--- |
| **Code & Docs** | `README.md`, `STEP_BY_STEP_GUIDE.md`, `PROJECT_FILES_EXPLAINED.md`, `NEXT_STEPS_100WORDS_AND_ALPHABET.md`, `asl_features.py`, `asl_model.py`, `sentence_builder.py`, `ollama_polisher.py`, `webcam_app.py`, `train_asl_kaggle.ipynb`, `train_alphabet_kaggle.ipynb`, `requirements.txt`, `.gitignore`, `tests/test_pipeline.py` | **Commit & push directly** |
| **Visuals & Diagram** | `assets/training_curves.png`, `assets/confusion_matrix.png`, `assets/alphabet_training_curves.png`, `assets/alphabet_confusion_matrix.png`, `assets/demo.gif`, `.archify/dataflow-asl-pipeline-20261208-235400/asl-pipeline.html`, `.archify/dataflow-asl-pipeline-20261208-235400/candidate.json`, `model/labels.json`, `model/alphabet_labels.json` | **Commit & push directly** |
| **Model Weights (`.pt`)** | `model/sign_model.pt`, `model/alphabet_model.pt` | Ignored by `.gitignore` by default — **upload to GitHub Releases** (e.g. `v2.0`) so visitors can download them cleanly |
| **Local Cache & Env** | `.venv/`, `__pycache__/`, `*.npz`, `model/mediapipe_tasks/*.task`, `.archify/*/*.finalize*.json`, `.archify/*/*.browser-check.json` | **Never upload** (auto-ignored by `.gitignore`) |

---

## Full Copy-Paste Kaggle Code (Synced With `.ipynb` Files)

### Part A — 100-Word + Face Landmarks Notebook (`train_asl_kaggle.ipynb`)

#### Cell 1 — Imports, Auto-Find Dataset, & Config (100 Words, 192 Features)
```python
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from IPython.display import FileLink
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

KAGGLE_INPUT = Path("/kaggle/input")
CANDIDATE_DIRS = [
    KAGGLE_INPUT / "asl-signs",
    KAGGLE_INPUT / "google-isolated-sign-language-recognition",
    KAGGLE_INPUT / "competitions" / "asl-signs",
    KAGGLE_INPUT / "competitions" / "google-isolated-sign-language-recognition",
]
DATA_DIR = next((p for p in CANDIDATE_DIRS if (p / "train.csv").exists()), None)
if DATA_DIR is None and KAGGLE_INPUT.exists():
    found = next(KAGGLE_INPUT.rglob("train.csv"), None)
    if found is not None:
        DATA_DIR = found.parent

if DATA_DIR is None:
    attached = [str(p) for p in KAGGLE_INPUT.iterdir()] if KAGGLE_INPUT.exists() else []
    raise FileNotFoundError(
        "Could not find train.csv inside /kaggle/input.\n"
        f"Currently attached inputs: {attached}\n"
        "Attach 'Google - Isolated Sign Language Recognition' (asl-signs) via '+ Add Input -> Competitions'."
    )

OUT_DIR = Path("/kaggle/working/output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CUSTOM_SIGNS = None
PRIORITY_SIGNS = [
    "hello", "thankyou", "yes", "no", "please", "water", "drink", "food",
    "home", "finish", "wait", "go", "like", "happy", "sad", "bad", "where", "who",
]
TOP_N_SIGNS = 100

SEQ_LEN = 32
EPOCHS = 55
BATCH_SIZE = 64
HIDDEN_DIM = 256
DROPOUT = 0.30
LR = 1.5e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using DATA_DIR:", DATA_DIR)
print("Using DEVICE:", DEVICE)
```

#### Cell 2 — Select 100 Signs from train.csv
```python
train_df = pd.read_csv(DATA_DIR / "train.csv")
print(
    f"Total rows in train.csv: {len(train_df):,} | "
    f"Unique signs: {train_df['sign'].nunique()} | "
    f"Participants: {train_df['participant_id'].nunique()}"
)

available_signs = set(train_df["sign"].unique())
ranked_signs = train_df["sign"].value_counts().index.tolist()

if CUSTOM_SIGNS:
    selected_signs = [s for s in CUSTOM_SIGNS if s in available_signs]
    missing = [s for s in CUSTOM_SIGNS if s not in available_signs]
    if missing:
        print("Skipped signs not in dataset:", missing)
else:
    chosen = [s for s in PRIORITY_SIGNS if s in available_signs]
    for s in ranked_signs:
        if len(chosen) >= TOP_N_SIGNS:
            break
        if s not in chosen:
            chosen.append(s)
    selected_signs = chosen[:TOP_N_SIGNS]

selected_signs = sorted(selected_signs)
assert len(selected_signs) >= 2, "Need at least 2 signs to train."

sub_df = train_df[train_df["sign"].isin(selected_signs)].reset_index(drop=True)
label_to_idx = {s: i for i, s in enumerate(selected_signs)}
sub_df["label"] = sub_df["sign"].map(label_to_idx)

print(f"Selected {len(selected_signs)} signs -> {len(sub_df):,} sequences")
print(selected_signs)
```

#### Cell 3 — Extract & Normalize 64 Landmarks (192 Features)
```python
# Landmark constants & preprocessing (synced with aslTEST/asl_features.py)
NUM_HAND_LANDMARKS = 21
POSE_INDICES = (11, 12, 13, 14, 15, 16)
FACE_INDICES = (
    10, 152, 4, 0, 13, 14, 17, 61, 291, 70, 105, 107, 300, 334, 336, 151,
)
_MIRROR_POSE_PAIRS = ((42, 43), (44, 45), (46, 47))
_MIRROR_FACE_PAIRS = ((55, 56), (57, 60), (58, 61), (59, 62))

NUM_BASE_LANDMARKS = NUM_HAND_LANDMARKS * 2 + len(POSE_INDICES)  # 48
NUM_LANDMARKS = NUM_BASE_LANDMARKS + len(FACE_INDICES)           # 64
NUM_FEATURES = NUM_LANDMARKS * 3                                 # 192


def normalize_frame(landmarks_xyz: np.ndarray) -> np.ndarray:
    pts = np.asarray(landmarks_xyz, dtype=np.float32).copy()
    valid_mask = ~np.isnan(pts).any(axis=1)
    if not np.any(valid_mask):
        return np.zeros((NUM_LANDMARKS, 3), dtype=np.float32)

    left_shoulder = pts[42]
    right_shoulder = pts[43]
    if valid_mask[42] and valid_mask[43]:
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


def resample_sequence(frames: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    seq = np.asarray(frames, dtype=np.float32)
    n_frames = len(seq)
    if n_frames == 0:
        return np.zeros((target_len, NUM_FEATURES), dtype=np.float32)
    if n_frames == 1:
        return np.repeat(seq, target_len, axis=0)
    if n_frames == target_len:
        return seq

    src_t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, NUM_FEATURES), dtype=np.float32)
    for col in range(NUM_FEATURES):
        out[:, col] = np.interp(dst_t, src_t, seq[:, col])
    return out


def extract_parquet(rel_path: str) -> np.ndarray:
    df = pd.read_parquet(
        DATA_DIR / rel_path,
        columns=["frame", "type", "landmark_index", "x", "y", "z"],
    )
    subset = df[df["type"].isin(["left_hand", "right_hand", "pose", "face"])]
    if subset.empty:
        return np.zeros((SEQ_LEN, NUM_FEATURES), dtype=np.float32)

    pose_lookup = {pose_idx: 42 + i for i, pose_idx in enumerate(POSE_INDICES)}
    face_lookup = {face_idx: NUM_BASE_LANDMARKS + i for i, face_idx in enumerate(FACE_INDICES)}
    frame_ids = np.sort(subset["frame"].unique())
    frame_to_row = {int(fid): idx for idx, fid in enumerate(frame_ids)}
    raw = np.full((len(frame_ids), NUM_LANDMARKS, 3), np.nan, dtype=np.float32)

    for row in subset.itertuples(index=False):
        t_idx = frame_to_row[int(row.frame)]
        lm_idx = int(row.landmark_index)
        if row.type == "left_hand" and 0 <= lm_idx < NUM_HAND_LANDMARKS:
            slot = lm_idx
        elif row.type == "right_hand" and 0 <= lm_idx < NUM_HAND_LANDMARKS:
            slot = NUM_HAND_LANDMARKS + lm_idx
        elif row.type == "pose" and lm_idx in pose_lookup:
            slot = pose_lookup[lm_idx]
        elif row.type == "face" and lm_idx in face_lookup:
            slot = face_lookup[lm_idx]
        else:
            continue
        raw[t_idx, slot, 0] = row.x
        raw[t_idx, slot, 1] = row.y
        raw[t_idx, slot, 2] = row.z

    hand_present = ~np.isnan(raw[:, :42, 0]).all(axis=1)
    if np.any(hand_present):
        raw = raw[hand_present]

    normed = np.stack([normalize_frame(f) for f in raw], axis=0)
    return resample_sequence(normed.reshape(len(normed), NUM_FEATURES), target_len=SEQ_LEN)


cache_file = Path(f"/kaggle/working/cached_features_{len(selected_signs)}c_{NUM_FEATURES}f.npz")
if cache_file.exists():
    cached = np.load(cache_file)
    X_all = cached["X"]
    y_all = cached["y"]
    groups_all = cached["groups"]
    print("Loaded cached features:", X_all.shape)
else:
    paths = sub_df["path"].tolist()
    print(f"Extracting {len(paths):,} parquet sequences ({NUM_FEATURES} features/frame)...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        feats = list(pool.map(extract_parquet, paths))
    X_all = np.stack(feats, axis=0)
    y_all = sub_df["label"].to_numpy(dtype=np.int64)
    groups_all = sub_df["participant_id"].to_numpy()
    np.savez_compressed(cache_file, X=X_all, y=y_all, groups=groups_all)
    print("Extracted & cached:", X_all.shape)
```

#### Cell 4 — Participant-Disjoint Train / Val / Test Split
```python
# Participant-disjoint train / val / test split (70% / 15% / 15%)
gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
train_idx, temp_idx = next(gss1.split(X_all, y_all, groups=groups_all))

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED + 1)
val_rel, test_rel = next(gss2.split(X_all[temp_idx], y_all[temp_idx], groups=groups_all[temp_idx]))
val_idx = temp_idx[val_rel]
test_idx = temp_idx[test_rel]

print(f"Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")
assert not (set(groups_all[train_idx]) & set(groups_all[val_idx])), "Participant leakage!"
assert not (set(groups_all[train_idx]) & set(groups_all[test_idx])), "Participant leakage!"
```

#### Cell 5 — Strong Augmentation, Dataset, & ASLSequenceClassifier (HIDDEN_DIM=256)
```python
def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    target_len, n_features = seq.shape
    work = seq.copy()

    # 1. Temporal speed / crop jitter
    if target_len >= 8 and rng.random() < 0.5:
        crop_len = int(rng.integers(max(6, int(target_len * 0.75)), target_len + 1))
        start = int(rng.integers(0, target_len - crop_len + 1))
        work = resample_sequence(work[start : start + crop_len], target_len=target_len)

    pts = work.reshape(target_len, NUM_LANDMARKS, 3)

    # 2. Horizontal mirror flip (invert x + swap L/R hands, pose, and face)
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
        for a, b in _MIRROR_FACE_PAIRS:
            tmp = pts[:, a, :].copy()
            pts[:, a, :] = pts[:, b, :]
            pts[:, b, :] = tmp

    nonzero = np.any(pts != 0.0, axis=2)

    # 3. Scale, shift, rotation, and sensor noise + frame dropout
    scale = float(rng.uniform(0.88, 1.12))
    pts[nonzero] *= scale
    shift = rng.normal(0.0, 0.03, size=(1, 1, 3)).astype(np.float32)
    pts[nonzero] += shift.repeat(target_len, axis=0).repeat(NUM_LANDMARKS, axis=1)[nonzero]

    angle = float(rng.uniform(-0.18, 0.18))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    x = pts[..., 0].copy()
    y = pts[..., 1].copy()
    pts[..., 0] = np.where(nonzero, x * cos_a - y * sin_a, 0.0)
    pts[..., 1] = np.where(nonzero, x * sin_a + y * cos_a, 0.0)

    noise = rng.normal(0.0, 0.015, size=pts.shape).astype(np.float32)
    pts[nonzero] += noise[nonzero]

    if rng.random() < 0.35:
        drop_mask = rng.random(target_len) < 0.08
        pts[drop_mask] = 0.0

    return pts.reshape(target_len, n_features)


class SignDataset(Dataset):
    def __init__(self, X, y, augment=False, seed=42):
        self.X = X
        self.y = y
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = augment_sequence(x, self.rng)
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(self.y[idx], dtype=torch.long)


class ASLSequenceClassifier(nn.Module):
    def __init__(self, num_classes, input_dim=NUM_FEATURES, hidden_dim=HIDDEN_DIM, num_layers=2, dropout=DROPOUT):
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_p = dropout

        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        h = self.stem(x.transpose(1, 2)).transpose(1, 2)
        seq_out, _ = self.lstm(h)
        pooled = torch.cat([seq_out.mean(dim=1), seq_out[:, -1, :]], dim=1)
        return self.head(pooled)


train_loader = DataLoader(SignDataset(X_all[train_idx], y_all[train_idx], augment=True, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(SignDataset(X_all[val_idx], y_all[val_idx], augment=False), batch_size=BATCH_SIZE)
test_loader = DataLoader(SignDataset(X_all[test_idx], y_all[test_idx], augment=False), batch_size=BATCH_SIZE)

model = ASLSequenceClassifier(num_classes=len(selected_signs)).to(DEVICE)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
```

#### Cell 6 — Train 55 Epochs & Save Best sign_model.pt + labels.json
```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=2e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_val_acc = -1.0
ckpt_path = OUT_DIR / "sign_model.pt"
labels_path = OUT_DIR / "labels.json"

for epoch in range(1, EPOCHS + 1):
    model.train()
    tr_loss, tr_correct, tr_total = 0.0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tr_loss += loss.item() * len(yb)
        tr_correct += (logits.argmax(dim=1) == yb).sum().item()
        tr_total += len(yb)

    scheduler.step()

    model.eval()
    va_loss, va_correct, va_total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            va_loss += loss.item() * len(yb)
            va_correct += (logits.argmax(dim=1) == yb).sum().item()
            va_total += len(yb)

    tr_loss /= tr_total
    va_loss /= va_total
    tr_acc = tr_correct / tr_total
    va_acc = va_correct / va_total
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["train_acc"].append(tr_acc)
    history["val_acc"].append(va_acc)

    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": {
                    "arch": "sequence_bilstm",
                    "num_classes": model.num_classes,
                    "input_dim": model.input_dim,
                    "hidden_dim": model.hidden_dim,
                    "num_layers": model.num_layers,
                    "dropout": model.dropout_p,
                    "seq_len": SEQ_LEN,
                },
                "labels": selected_signs,
                "meta": {"best_val_acc": best_val_acc, "epoch": epoch},
            },
            ckpt_path,
        )
        labels_path.write_text(
            json.dumps({str(i): s for i, s in enumerate(selected_signs)}, indent=2),
            encoding="utf-8",
        )

    if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={tr_loss:.4f} acc={tr_acc:.3f} | "
            f"val_loss={va_loss:.4f} acc={va_acc:.3f}"
        )

print(f"Best validation accuracy: {best_val_acc:.3%}")
print("Saved checkpoint to:", ckpt_path)
```

#### Cell 7 — Evaluate, Plot Charts, Zip & Download (asl_outputs.zip)
```python
payload = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
model.load_state_dict(payload["state_dict"])
model.eval()

all_preds, all_true = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        logits = model(xb.to(DEVICE))
        all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        all_true.extend(yb.numpy().tolist())

test_acc = np.mean(np.array(all_preds) == np.array(all_true))
print(f"Test Accuracy (unseen signers): {test_acc:.3%}\n")
print(classification_report(all_true, all_preds, target_names=selected_signs, zero_division=0))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history["train_loss"], label="Train Loss")
ax1.plot(history["val_loss"], label="Val Loss")
ax1.set_title("Loss Curve")
ax1.set_xlabel("Epoch")
ax1.legend()
ax2.plot(history["train_acc"], label="Train Acc")
ax2.plot(history["val_acc"], label="Val Acc")
ax2.set_title("Accuracy Curve")
ax2.set_xlabel("Epoch")
ax2.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.png", dpi=150)
plt.show()

cm = confusion_matrix(all_true, all_preds, normalize="true")
fig, ax = plt.subplots(figsize=(16, 14))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(selected_signs)))
ax.set_yticks(range(len(selected_signs)))
ax.set_xticklabels(selected_signs, rotation=75, ha="right", fontsize=6)
ax.set_yticklabels(selected_signs, fontsize=6)
ax.set_title(f"Confusion Matrix ({len(selected_signs)} Signs | Test Acc: {test_acc:.1%})")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
plt.show()

zip_file = shutil.make_archive("/kaggle/working/asl_outputs", "zip", str(OUT_DIR))
print("Created bundle:", zip_file)
FileLink("asl_outputs.zip")
```


---

### Part B — 26-Alphabet (`A–Z`) Notebook (`train_alphabet_kaggle.ipynb`)

#### Cell 1 — Install MediaPipe & Auto-Find asl-alphabet Folders
```python
!pip install -q mediapipe

import json
import random
import shutil
import string
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from IPython.display import FileLink
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

KAGGLE_INPUT = Path("/kaggle/input")
ALPHA_DIR = next(
    (p.parent for p in KAGGLE_INPUT.rglob("*") if p.is_dir() and p.name == "A" and any(p.glob("*.jpg"))),
    None,
)
if ALPHA_DIR is None:
    raise FileNotFoundError("Could not find A..Z image folders under /kaggle/input. Attach grassknoted/asl-alphabet.")

OUT_DIR = Path("/kaggle/working/alphabet_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LETTERS = list(string.ascii_uppercase)  # A..Z (26 classes)
MAX_PER_CLASS = 1000
EPOCHS = 35
BATCH_SIZE = 128
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Found ASL Alphabet directory:", ALPHA_DIR)
print("Using DEVICE:", DEVICE)
```

#### Cell 2 — Extract Pixel-Scaled 21-Hand Landmarks (63 Features)
```python
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
TASK_PATH = Path("/kaggle/working/hand_landmarker.task")
if not TASK_PATH.exists():
    urllib.request.urlretrieve(TASK_URL, TASK_PATH)

detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(TASK_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.4,
    )
)


def normalize_single_hand(lms, width: float, height: float) -> np.ndarray:
    # Multiply by pixel dimensions so square training photos and 3:4 webcam crops stay isotropic.
    pts = np.array([[lm.x * width, lm.y * height, lm.z * width] for lm in lms[:21]], dtype=np.float32)
    pts -= pts[0].copy()
    palm_scale = float(np.linalg.norm(pts[9, :2]))
    if not np.isfinite(palm_scale) or palm_scale < 1e-4:
        palm_scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1))) or 1.0
    pts /= palm_scale
    pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(pts.reshape(63), -10.0, 10.0)


cache_path = Path("/kaggle/working/alphabet_landmarks_26c_63f.npz")
if cache_path.exists():
    cached = np.load(cache_path)
    X_alpha, y_alpha = cached["X"], cached["y"]
    print("Loaded cached alphabet landmarks:", X_alpha.shape)
else:
    X_list, y_list = [], []
    for cls_idx, letter in enumerate(LETTERS):
        img_paths = sorted((ALPHA_DIR / letter).glob("*.jpg"))
        random.Random(SEED + cls_idx).shuffle(img_paths)
        kept = 0
        for img_path in img_paths[:MAX_PER_CLASS]:
            mp_image = mp.Image.create_from_file(str(img_path))
            res = detector.detect(mp_image)
            if not res.hand_landmarks:
                continue
            X_list.append(normalize_single_hand(res.hand_landmarks[0], mp_image.width, mp_image.height))
            y_list.append(cls_idx)
            kept += 1
        print(f"{letter}: extracted {kept} / {min(len(img_paths), MAX_PER_CLASS)} hands")

    X_alpha = np.stack(X_list, axis=0)
    y_alpha = np.array(y_list, dtype=np.int64)
    np.savez_compressed(cache_path, X=X_alpha, y=y_alpha)
    print("Saved alphabet dataset:", X_alpha.shape)

detector.close()
```

#### Cell 3 — Train AlphabetMLP with Horizontal Flip Augmentation
```python
X_train, X_temp, y_train, y_temp = train_test_split(
    X_alpha, y_alpha, test_size=0.20, stratify=y_alpha, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)


class AlphabetDataset(Dataset):
    def __init__(self, X, y, augment=False, seed=42):
        self.X = X
        self.y = y
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        pts = self.X[idx].reshape(21, 3).copy()
        if self.augment:
            if self.rng.random() < 0.5:
                pts[:, 0] *= -1.0  # Left/right hand flip invariance
            pts *= float(self.rng.uniform(0.92, 1.08))
            ang = float(self.rng.uniform(-0.18, 0.18))
            c, s = np.cos(ang), np.sin(ang)
            x, y = pts[:, 0].copy(), pts[:, 1].copy()
            pts[:, 0] = x * c - y * s
            pts[:, 1] = x * s + y * c
            pts += self.rng.normal(0.0, 0.015, size=pts.shape).astype(np.float32)
        return torch.from_numpy(pts.reshape(63)), torch.tensor(self.y[idx], dtype=torch.long)


class AlphabetMLP(nn.Module):
    def __init__(self, num_classes=26, input_dim=63):
        super().__init__()
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


tr_loader = DataLoader(AlphabetDataset(X_train, y_train, augment=True, seed=SEED), batch_size=BATCH_SIZE, shuffle=True)
va_loader = DataLoader(AlphabetDataset(X_val, y_val, augment=False), batch_size=BATCH_SIZE)
te_loader = DataLoader(AlphabetDataset(X_test, y_test, augment=False), batch_size=BATCH_SIZE)

alpha_model = AlphabetMLP(num_classes=len(LETTERS)).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(alpha_model.parameters(), lr=LR, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

alpha_hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_acc = -1.0
alpha_ckpt = OUT_DIR / "alphabet_model.pt"
alpha_lbls = OUT_DIR / "alphabet_labels.json"

for epoch in range(1, EPOCHS + 1):
    alpha_model.train()
    tr_loss, tr_ok, tr_n = 0.0, 0, 0
    for xb, yb in tr_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = alpha_model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        tr_loss += loss.item() * len(yb)
        tr_ok += (logits.argmax(dim=1) == yb).sum().item()
        tr_n += len(yb)
    scheduler.step()

    alpha_model.eval()
    va_loss, va_ok, va_n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in va_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = alpha_model(xb)
            loss = criterion(logits, yb)
            va_loss += loss.item() * len(yb)
            va_ok += (logits.argmax(dim=1) == yb).sum().item()
            va_n += len(yb)

    alpha_hist["train_loss"].append(tr_loss / tr_n)
    alpha_hist["val_loss"].append(va_loss / va_n)
    alpha_hist["train_acc"].append(tr_ok / tr_n)
    alpha_hist["val_acc"].append(va_ok / va_n)

    if (va_ok / va_n) > best_acc:
        best_acc = va_ok / va_n
        torch.save(
            {
                "state_dict": alpha_model.state_dict(),
                "config": {"arch": "alphabet_mlp", "num_classes": len(LETTERS), "input_dim": 63},
                "labels": LETTERS,
                "meta": {"best_val_acc": best_acc, "epoch": epoch},
            },
            alpha_ckpt,
        )
        alpha_lbls.write_text(json.dumps({str(i): c for i, c in enumerate(LETTERS)}, indent=2), encoding="utf-8")

    if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
        print(f"Epoch {epoch:02d}/{EPOCHS} | train_acc={tr_ok/tr_n:.3f} | val_acc={va_ok/va_n:.3f}")
```

#### Cell 4 — Evaluate, Plot, Zip & Download (alphabet_outputs.zip)
```python
payload = torch.load(alpha_ckpt, map_location=DEVICE, weights_only=True)
alpha_model.load_state_dict(payload["state_dict"])
alpha_model.eval()

preds, truths = [], []
with torch.no_grad():
    for xb, yb in te_loader:
        logits = alpha_model(xb.to(DEVICE))
        preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        truths.extend(yb.numpy().tolist())

test_acc = np.mean(np.array(preds) == np.array(truths))
print(f"Alphabet Random-Split Accuracy (optimistic on burst shots; verify on live webcam!): {test_acc:.3%}\n")
print(classification_report(truths, preds, target_names=LETTERS, zero_division=0))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(alpha_hist["train_loss"], label="Train Loss")
ax1.plot(alpha_hist["val_loss"], label="Val Loss")
ax1.set_title("Alphabet Loss")
ax1.legend()
ax2.plot(alpha_hist["train_acc"], label="Train Acc")
ax2.plot(alpha_hist["val_acc"], label="Val Acc")
ax2.set_title("Alphabet Accuracy")
ax2.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "alphabet_training_curves.png", dpi=150)
plt.show()

cm = confusion_matrix(truths, preds, normalize="true")
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(LETTERS)))
ax.set_yticks(range(len(LETTERS)))
ax.set_xticklabels(LETTERS, fontsize=8)
ax.set_yticklabels(LETTERS, fontsize=8)
ax.set_title(f"ASL Alphabet Confusion Matrix (Random-Split Acc: {test_acc:.1%})")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(OUT_DIR / "alphabet_confusion_matrix.png", dpi=150)
plt.show()

zip_path = shutil.make_archive("/kaggle/working/alphabet_outputs", "zip", str(OUT_DIR))
print("Created bundle:", zip_path)
FileLink("alphabet_outputs.zip")
```


### After Downloading Both Zips to Windows — Final Folder Check
```text
c:\Users\aksh7\Documents\personal_llm\aslTEST\
├── model\
│   ├── sign_model.pt                   <-- from asl_outputs.zip
│   ├── labels.json                     <-- from asl_outputs.zip
│   ├── alphabet_model.pt               <-- from alphabet_outputs.zip
│   ├── alphabet_labels.json            <-- from alphabet_outputs.zip
│   └── mediapipe_tasks\                <-- already present (auto-downloaded)
└── assets\
    ├── training_curves.png             <-- from asl_outputs.zip
    ├── confusion_matrix.png            <-- from asl_outputs.zip
    ├── alphabet_training_curves.png    <-- from alphabet_outputs.zip
    ├── alphabet_confusion_matrix.png   <-- from alphabet_outputs.zip
    └── demo.gif                        <-- you record this after testing locally
```
