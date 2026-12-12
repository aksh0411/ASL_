# `aslTEST/` — Project Files & Code Architecture Explained

This document explains **every file and folder** in `aslTEST/`, what **role** it plays, and **what type of code** is written inside it—so you can understand the whole project and explain it clearly on GitHub.

---

## Folder Overview

```text
aslTEST/
├── README.md                              # GitHub front page: flow diagram, results, quickstart & limitations
├── STEP_BY_STEP_GUIDE.md                  # How to train on Kaggle, run on Windows, and post on GitHub
├── PROJECT_FILES_EXPLAINED.md             # This file: detailed breakdown of every file & code type
├── NEXT_STEPS_100WORDS_AND_ALPHABET.md    # 100-word + 26-alphabet roadmap & copy-paste Kaggle code
├── train_asl_kaggle.ipynb                 # Kaggle notebook for 100 ASL words (192 features)
├── train_alphabet_kaggle.ipynb            # Kaggle notebook for 26 ASL letters A-Z (63 features)
├── asl_features.py                        # Shared math & preprocessing (NumPy + Pandas)
├── asl_model.py                           # Neural network architectures & save/load (PyTorch)
├── sentence_builder.py                    # Anti-flicker debouncer & word-to-sentence builder (Pure Python)
├── ollama_polisher.py                     # Non-blocking background client for local Ollama (llama3.2:3b)
├── webcam_app.py                          # Live webcam app (OpenCV + MediaPipe Tasks + PyTorch + Ollama)
├── requirements.txt                       # Python libraries needed on Windows
├── .gitignore                             # Keeps .venv/, cache, and large weights out of Git
├── .archify/
│   ├── dataflow-asl-pipeline-20261208-235400/
│   │   ├── candidate.json                 # Validated Archify dataflow specification
│   │   └── asl-pipeline.html              # Interactive standalone HTML dataflow diagram
│   ├── sequence-asl-live-loop-20261212-163200/
│   │   ├── candidate.json                 # Validated Archify sequence specification
│   │   └── asl-live-loop.html             # Interactive standalone HTML sequence diagram
│   └── workflow-asl-flowchart-20261212-163200/
│       ├── candidate.json                 # Validated Archify workflow flowchart specification
│       └── asl-flowchart.html             # Interactive standalone HTML flowchart diagram
├── tests/
│   └── test_pipeline.py                   # Automated tests (unittest)
├── model/
│   ├── .gitkeep                           # Keeps empty folder tracked in Git
│   ├── sign_model.pt                      # Trained word weights (100 ASL signs, 192 features)
│   ├── labels.json                        # Word index (0..99) -> ASL word map
│   ├── alphabet_model.pt                  # Trained A-Z letter weights (26 classes, 63 features)
│   ├── alphabet_labels.json               # Letter index (0..25) -> A..Z map
│   └── mediapipe_tasks/                   # Auto-downloaded Google .task bundles for hand, pose & face detection
│       ├── hand_landmarker.task
│       ├── pose_landmarker_lite.task
│       └── face_landmarker.task
├── assets/
│   ├── .gitkeep                           # Keeps empty folder tracked in Git
│   ├── training_curves.png                # 100-word loss & accuracy plots for GitHub
│   ├── confusion_matrix.png               # 100-word confusion matrix (71.2% test acc)
│   ├── alphabet_training_curves.png       # A-Z loss & accuracy plots for GitHub
│   ├── alphabet_confusion_matrix.png      # A-Z confusion matrix (97.4% random-split acc)
│   └── demo.gif                           # (You record this next) Live webcam demo GIF for GitHub README
└── .venv/                                 # Local Windows Python environment (ignored by Git)
```

---

## How the Files Connect

### 1. Training Pipeline (runs on **Kaggle GPU**)
```text
Kaggle GISLR .parquet files
   │
   ▼  (train_asl_kaggle.ipynb — Pandas + NumPy landmark normalization)
(N, 32, 192) sequences (hands + pose + 16 face dots) + participant_id splits
   │
   ▼  (train_asl_kaggle.ipynb — PyTorch Conv1D + BiLSTM training loop)
model/sign_model.pt + model/labels.json + assets/*.png + asl_outputs.zip
```

### 2. Live Webcam Pipeline (runs **offline on your Windows laptop**)
```text
webcam_app.py (OpenCV reads webcam -> 3:4 portrait center crop)
   │
   ▼  MediaPipe Tasks (hand_landmarker.task + pose_landmarker_lite.task + face_landmarker.task)
64 raw 3D landmarks per frame (48 if running a v1 checkpoint)
   │
   ▼  asl_features.py (normalize_frame -> 192 or 144 numbers/frame, 32-frame rolling buffer)
(1, 32, 192) PyTorch tensor
   │
   ▼  asl_model.py (load_checkpoint -> ASLSequenceClassifier forward pass)
Predicted word + confidence (e.g. "water", 92%)
   │
   ▼  sentence_builder.py (SentenceBuilder debounce + cooldown)
Raw signs on HUD -> "HELLO PLEASE WATER"
   │
   ▼  ollama_polisher.py (background HTTP call to local Ollama llama3.2:3b)
Natural English on HUD -> "Hello, could I please have some water?"
```

---

## File-by-File Breakdown

### 1. `train_asl_kaggle.ipynb`
- **Role:** The **training notebook** you upload to Kaggle. It reads Google's *Isolated Sign Language Recognition* dataset, filters down to your chosen ASL words (25 by default), splits people cleanly between train/val/test, trains the neural network on a GPU, and exports your trained model + GitHub charts.
- **Type of code:** Jupyter Notebook (Markdown + Python data science & deep learning code using `pandas`, `numpy`, `scikit-learn`, `torch`, and `matplotlib`).
- **Why it keeps copies of feature/model code inside:** So you only have to upload **one single notebook file** to Kaggle without uploading extra `.py` modules.
- **Key stages inside the notebook:**
  1. **Config & Dataset Detection:** Finds `/kaggle/input/google-isolated-sign-language-recognition/train.csv` and picks `CUSTOM_SIGNS` (or `TOP_N_SIGNS`).
  2. **Parquet Extraction (`extract_parquet`):** Reads `frame`, `type`, `landmark_index`, `x`, `y`, `z` from `.parquet` files using 4 worker threads and caches the result to `cached_features.npz`.
  3. **Participant-Disjoint Splitting (`GroupShuffleSplit`):** Splits by `participant_id` (70% train / 15% val / 15% test) so validation/test scores measure generalization to **unseen signers**.
  4. **Training Loop:** Trains `ASLSequenceClassifier` for 40 epochs with `AdamW`, cosine learning-rate schedule, label smoothing (`0.05`), and saves the best checkpoint (`sign_model.pt` + `labels.json`).
  5. **Evaluation & Plots:** Runs on the unseen test participants, prints `classification_report`, and saves `training_curves.png` and `confusion_matrix.png`.

---

### 2. `asl_features.py`
- **Role:** The **shared math & preprocessing module**. Its job is to make sure the numbers going into the model during **live webcam inference** are formatted in the **exact same way** as the numbers used during **Kaggle training**.
- **Type of code:** Numerical array processing & geometry (`numpy` + `pandas`, no neural network code).
- **Key constants & functions:**
  - `NUM_LANDMARKS = 64`, `NUM_FEATURES = 192`, `DEFAULT_SEQ_LEN = 32` — `21` left hand + `21` right hand + `6` upper-body pose joints + `16` face landmarks (forehead, chin, nose, lips, mouth corners, eyebrows) × `(x, y, z)`. Also keeps `NUM_BASE_LANDMARKS = 48` (`144` features) for v1 compatibility.
  - `normalize_frame(landmarks_xyz)` — Centers every frame at the midpoint between both shoulders and divides by shoulder width (falling back to valid-landmark mean/std if shoulders aren't visible). Missing `NaN` joints become `0.0`. This makes the AI ignore where you sit in the camera or how close you are.
  - `resample_sequence(frames, target_len=32)` — Uses linear interpolation (`np.interp`) to turn any clip length into exactly `32` frames.
  - `extract_from_gislr_dataframe(df, include_face=True)` — Converts one Kaggle `.parquet` DataFrame into shape `(32, 192)` (or `(32, 144)`).
  - `landmarks_list_to_array(left_hand, right_hand, pose, face, include_face=True)` — Converts live MediaPipe webcam landmarks for a single frame into shape `(192,)` or `(144,)`.
  - `augment_sequence(seq, rng)` — Applies small random scale (`±10%`), rotation (`±8°`), and sensor noise during training while keeping absent (`0.0`) landmarks zeroed out.

---

### 3. `asl_model.py`
- **Role:** Defines the **AI model architecture** and handles saving/loading the trained weights safely.
- **Type of code:** PyTorch deep learning (`torch.nn` neural network layers + `torch.save` / `torch.load` serialization).
- **Key class & functions:**
  - `ASLSequenceClassifier(nn.Module)` — Takes input shape `(batch, 32, 144)`:
    1. **1D Convolution stem (`nn.Conv1d` + `BatchNorm1d` + `GELU`):** Smooths frame-to-frame hand jitter and extracts local short-window motion features.
    2. **2-layer Bidirectional LSTM (`nn.LSTM`):** Reads the 32-frame sequence both forward and backward in time to understand full gesture movement.
    3. **Pooling + Classifier Head (`LayerNorm` + `Linear` + `GELU` + `Dropout` + `Linear`):** Combines the sequence average and final step to output probability scores (`logits`) for every ASL word.
  - `save_checkpoint(...)` — Bundles `state_dict`, model architecture hyperparameters (`config`), `labels`, and metadata into `sign_model.pt` plus `labels.json`.
  - `load_checkpoint(checkpoint_path, device)` — Rebuilds the exact `ASLSequenceClassifier` from the saved `config` and loads its trained weights using `weights_only=True`.

---

### 4. `sentence_builder.py`
- **Role:** Turns noisy frame-by-frame predictions into a **clean, readable sentence** without spamming duplicate words.
- **Type of code:** Pure Python state machine / logic (zero external libraries—no PyTorch or OpenCV needed, making it super fast and easy to test).
- **Key class & methods:**
  - `SentenceBuilder`:
    - `update(label, confidence, hands_visible)` — Requires the same word to appear with confidence `>= 0.80` for `6` consecutive frames before adding it to the sentence. Locks that word until you either sign a different word or drop your hands for `10` frames (`pause_reset_frames`) so you can intentionally repeat the same word.
    - `undo()` — Removes the last added word (mapped to `Backspace`).
    - `clear()` — Resets the sentence (mapped to `C`).
    - `.sentence` — Returns `" ".join(self.words)`.

---

### 5. `ollama_polisher.py`
- **Role:** Rewrites raw ASL sign keywords (`"NO HELLO FOOD WAIT FINISH"`) into natural English using your local Ollama `llama3.2:3b` model without blocking the webcam loop.
- **Type of code:** Standard-library HTTP client + background worker thread (`urllib.request`, `json`, `threading`).
- **Key parts inside:**
  - `build_gloss_prompt(words)` — Constrains Ollama to output one concise English sentence without chatty filler.
  - `polish_once(...)` — Synchronous helper hitting `http://localhost:11434/api/generate`.
  - `OllamaSentencePolisher` — Daemon worker thread with `request_polish()`, `get_state()`, `clear()`, and graceful offline fallback.

---

### 6. `webcam_app.py`
- **Role:** The **live Windows desktop application** you run after training. It reads your webcam, detects hands, pose, and face with Google MediaPipe, runs your PyTorch model in real time, triggers Ollama on pauses or `Space`, and draws the 3-line HUD on screen.
- **Type of code:** Computer vision + real-time inference loop (`cv2` OpenCV, `mediapipe.tasks` vision API, `collections.deque`, and `torch`).
- **Key parts inside:**
  - `ensure_task_bundle(...)` — Automatically downloads Google's `hand_landmarker.task`, `pose_landmarker_lite.task`, and `face_landmarker.task` models.
  - `LandmarkExtractor` — Uses MediaPipe Tasks (`HandLandmarker` + `PoseLandmarker` + optional `FaceLandmarker`), auto-toggling face mode based on `input_dim` (`144` v1 vs `192` v2).
  - `center_portrait_crop(frame)` — Crops the center `3:4` portrait region of your landscape webcam so framing matches the vertical smartphone videos in the Google Kaggle dataset.
  - `main()` — Runs MediaPipe on the **unflipped** crop, keeps a `32`-frame rolling `deque`, evaluates PyTorch, feeds `SentenceBuilder` + `OllamaSentencePolisher`, and mirrors the display window.

---

### 7. `tests/test_pipeline.py`
- **Role:** Automated **verification & regression tests** to prove the math, model shapes, checkpoint save/load, sentence builder, and Ollama polisher work correctly without needing a webcam or Kaggle account.
- **Type of code:** Python `unittest` test suite (`numpy`, `pandas`, `torch`, `tempfile`).
- **What the 8 tests check:**
  1. `test_normalization_translation_and_scale_invariance_v2` — Shifting/scaling 64-landmark frames gives identical normalized outputs.
  2. `test_all_nan_frame_returns_zeros` — Empty v1 and v2 frames return zeros instead of crashing with `NaN`.
  3. `test_resample_sequence_lengths` — Short, long, 1-frame, and empty sequences resample cleanly to `(32, F)`.
  4. `test_gislr_parquet_extraction_and_webcam_parity_with_face` — Synthetic Kaggle `.parquet` data and webcam landmark input match 1:1 on v2 (`192`) and stay backward-compatible on v1 (`144`).
  5. `test_augmentation_preserves_zero_padding` — Training augmentation does not inject noise into absent landmarks.
  6. `test_model_train_save_load_roundtrip_192` — Trains the `192`-feature PyTorch model, confirms loss drops, saves `sign_model.pt` + `labels.json`, reloads, and checks exact output parity.
  7. `test_sentence_builder_debounce_and_pause_reset` — Confirms low-confidence rejection, streak committing, anti-spam locking, pause reset, `undo()`, and `clear()`.
  8. `test_ollama_polisher_prompt_and_async_worker` — Verifies prompt construction, quote stripping, and background thread state updates.

---

### 7. Supporting & Generated Files
- **`requirements.txt`** — Lists `torch`, `numpy`, `opencv-python`, and `mediapipe>=0.10.30` for reproducing your local setup.
- **`.gitignore`** — Prevents `.venv/`, `__pycache__/`, `.npz` caches, downloaded `.task` bundles, and `.pt` checkpoints from cluttering your GitHub repository.
- **`STEP_BY_STEP_GUIDE.md`** — Walkthrough from Kaggle training to recording your GitHub GIF.
- **`model/mediapipe_tasks/*.task`** — Pre-trained Google TFLite task bundles used only to locate hand & body dots (they do **not** know ASL signs—your PyTorch model does).
- **`model/sign_model.pt` & `model/labels.json`** — Created by `train_asl_kaggle.ipynb` once you finish training on Kaggle.
- **`assets/training_curves.png`, `assets/confusion_matrix.png`, `assets/demo.gif`** — Visual proof & live demo images for your GitHub `README.md`.
