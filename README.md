# Real-Time ASL Word & Fingerspelling Translator

A vision-based American Sign Language (ASL) interpreter built with **PyTorch**, **MediaPipe**, **OpenCV**, and a local **Ollama (`llama3.2:3b`)** model. It reads hand, upper-body pose, and facial landmarks from a standard laptop webcam—no sensor gloves or plain-wall background required—and outputs both **detected ASL signs** and a **grammatically rewritten English sentence** on screen.

![How ASL Landmark Recognition Works](assets/how_recognition_works.png)

> **Interactive Diagrams (Archify HTML):**
> - [Dataflow Pipeline](.archify/dataflow-asl-pipeline-20261208-235400/asl-pipeline.html) — 5-stage Kaggle training + local webcam architecture
> - [Live Sequence Diagram](.archify/sequence-asl-live-loop-20261212-163200/asl-live-loop.html) — step-by-step live frame-to-sentence call chain
> - [Dual-Mode Flowchart](.archify/workflow-asl-flowchart-20261212-163200/asl-flowchart.html) — `WORDS` (BiLSTM) vs `SPELL` (`AlphabetMLP`) + Ollama flow

---

## 1. Introduction & Problem Statement

Sign language is the primary communication method for millions of deaf and hard-of-hearing people, yet most people outside that community cannot read it. Bridging that gap with software comes down to two approaches:

1. **Sensor gloves / hardware trackers:** Accurate, but expensive and impractical for everyday use.
2. **Webcam computer vision (this project):** Requires only a built-in laptop camera.

### Why Raw Camera Pixels Fail in Real Rooms
If you train a regular image CNN directly on raw webcam photos (or grayscale + binary thresholded crops), the model easily memorizes lighting conditions and bedroom walls. If you move to a darker room or wear a different shirt, accuracy drops.

**How this project solves it:** Instead of feeding raw pixels—or drawing skeleton lines onto white images—we run Google **MediaPipe** to extract **3D joint coordinates `(x, y, z)`**, normalize them relative to your shoulders or wrist, and feed **only numbers** into our PyTorch neural networks. Lighting and wall color are thrown away before the classifier ever sees a frame.

---

## 2. Objective & Scope

- **Objective:** Train two lightweight PyTorch models on Kaggle GPUs—one for **100 moving ASL words** and one for **26 static fingerspelling letters (`A–Z`)**—and run them offline on a Windows laptop webcam with local Ollama sentence polishing.
- **Scope:**
  - Recognizes **100 isolated ASL words** in `WORDS` mode (full list in [labels.json](model/labels.json)).
  - Recognizes **26 letters (`A–Z`)** in `SPELL` mode (toggled with `Tab`) to spell names or words outside the 100-word dictionary.
  - Combines detected signs into a clean English sentence using local **Ollama (`llama3.2:3b`)**.

---

## 3. System Flow Diagrams

### Sequence Flow (Live Webcam Loop)
```mermaid
sequenceDiagram
    participant User
    participant Webcam as OpenCV Webcam
    participant MP as MediaPipe Tasks (VIDEO)
    participant PyTorch as BiLSTM / AlphabetMLP
    participant Builder as SentenceBuilder
    participant Ollama as Ollama (llama3.2:3b)

    User->>Webcam: Performs ASL sign or letter
    Webcam->>MP: 3:4 portrait RGB crop
    MP->>PyTorch: Normalized coordinates (192 or 63 dims)
    PyTorch-->>Builder: Class probabilities + margin filter
    Builder-->>User: Updates live Signs bar on HUD
    Note over Builder,Ollama: On 1.5s hands-down pause or Spacebar
    Builder->>Ollama: Raw ASL gloss list (async thread)
    Ollama-->>User: Natural English sentence on HUD
```

### Data Flow (DFD Overview)
```mermaid
flowchart LR
    Cam["Laptop Webcam (30 FPS target)"] -->|3:4 RGB crop| MP["MediaPipe Tasks (Hand + Pose + Face)"]
    MP -->|64 landmarks| NormW["Shoulder Normalization (192 x 32 frames)"]
    MP -->|21 hand landmarks| NormA["Pixel-Space Wrist Normalization (63 x 1 frame)"]
    NormW -->|"WORDS mode"| BiLSTM["Conv1D + BiLSTM (sign_model.pt)"]
    NormA -->|"SPELL mode (Tab)"| MLP["AlphabetMLP (alphabet_model.pt)"]
    BiLSTM -->|"word + confidence"| Debounce["SentenceBuilder"]
    MLP -->|"letter + confidence"| Debounce
    Debounce -->|"raw Signs"| HUD["OpenCV HUD Window"]
    Debounce -->|"pause / Space"| LLM["Ollama llama3.2:3b"]
    LLM -->|"rewritten English"| HUD
```

---

## 4. How Each Module Works

### Module 1: Data Acquisition
- **100 Moving Words (`asl-signs`):** Uses Google's *Isolated Sign Language Recognition* dataset on Kaggle (~94,000 `.parquet` landmark sequences across 250 ASL signs). We filter to **100 signs** (including `hello`, `thankyou`, `yes`, `no`, `please`, `water`, `drink`, `food`, `home`, `finish`, `wait`, `go`, `like`, `happy`, `sad`, `bad`, `where`, `who`, plus the top populated classes).
- **26 Static Letters (`grassknoted/asl-alphabet`):** Uses 1,000 images per letter (`A–Z`, 26,000 total) and converts each image into 21 MediaPipe hand landmarks so the classifier never sees Kaggle's plain backgrounds.

### Module 2: Pre-Processing & Normalization ([asl_features.py](asl_features.py))
- **Word sequences (`192` features/frame × `32` frames):**
  - Extracts `21` left hand + `21` right hand + `6` upper-body pose joints (`11–16`: shoulders, elbows, wrists) + `16` face landmarks (`forehead`, `chin`, `nose`, `lips`, `mouth corners`, `eyebrows`).
  - Centers every frame at the midpoint between both shoulders and divides by shoulder width, making coordinates invariant to where you sit or how close you are to the camera.
  - Resamples clips uniformly to `32` frames.
- **Alphabet snapshots (`63` features/frame):**
  - Multiplies normalized `(x, y, z)` by `(width, height, width)` in pixel space so square `200×200` training images and `3:4` portrait webcam crops have zero aspect-ratio stretching.
  - Centers at wrist (`0`) and scales by palm length (`0 → 9`).
- **Training Augmentations (to reduce overfitting):**
  - **Words:** 50% temporal crop/speed jitter, 50% horizontal mirror flip (inverting `x` and swapping left↔right hand, pose, and face pairs), scale/shift/rotation jitter, sensor noise, and occasional frame dropout.
  - **Alphabets:** 50% horizontal flip (`pts[:, 0] *= -1`) for left/right hand invariance, plus scale, rotation, and Gaussian jitter.

### Module 3: Gesture Classification Models ([asl_model.py](asl_model.py))
- **Word Classifier (`ASLSequenceClassifier`):**
  1. **1D Convolution (`Conv1d` + `BatchNorm1d` + `GELU`):** Smooths frame-to-frame jitter and captures local motion over 3-frame windows.
  2. **2-Layer Bidirectional LSTM (`hidden_dim=256`):** Reads the 32-frame gesture forward and backward in time so moving signs (`hello`, `thankyou`, `water`) are learned as trajectories, not static snapshots.
  3. **Pooling + Linear Head:** Concatenates sequence mean and final hidden state → `LayerNorm` → `Linear` → `100` word probabilities.
- **Alphabet Classifier (`AlphabetMLP`):**
  - 3-layer Multi-Layer Perceptron (`63 → 256 → 128 → 26`) with `LayerNorm`, `GELU`, and `Dropout`. Because MediaPipe already turns the hand into 21 clean coordinates, an MLP is faster and cleaner than running a 2D image CNN.

### Module 4: Real-Time Tracking, Debouncing & Ollama Rewrite
- **[webcam_app.py](webcam_app.py):**
  - Uses MediaPipe Tasks **`RunningMode.VIDEO`** (`detect_for_video` with strictly increasing timestamps) for faster temporal tracking, and throttles `FaceLandmarker` (`--face-stride 3`) to save CPU.
  - Displays live **`FPS:`** and active hands (`[L]`, `[R]`, `[L+R]`), and averages the last `3` softmax probability vectors (`--smooth 3`) to cut flicker.
- **[sentence_builder.py](sentence_builder.py):**
  - Commits a word only after `4` consecutive frames with confidence `>= 0.72` and `top1 - top2 >= 0.12` (or `8` frames at `>= 0.80` for letters), preventing accidental double-triggers.
- **[ollama_polisher.py](ollama_polisher.py):**
  - Runs `llama3.2:3b` via local `http://localhost:11434/api/generate` (`keep_alive: "10m"`, `35s` timeout, startup warmup) on a **background thread** so OpenCV never stalls.

---

## 5. How I Trained the Models on Kaggle (Reproducible Steps)

1. **100-Word Model ([train_asl_kaggle.ipynb](train_asl_kaggle.ipynb)):**
   - Joined [Google - Isolated Sign Language Recognition](https://www.kaggle.com/competitions/google-isolated-sign-language-recognition) and accepted rules.
   - Imported `train_asl_kaggle.ipynb` into Kaggle, attached **Competitions → `asl-signs`**, set **Accelerator → `GPU T4 x2`**, and ran **Save Version → Save & Run All (Commit)**.
   - Split data strictly by **`participant_id`** (`70%` train / `15%` val / `15%` test) so unseen signers are tested, then trained `55` epochs (`AdamW`, `CosineAnnealingLR`, label smoothing `0.05`).
   - Downloaded `asl_outputs.zip` and placed `sign_model.pt` + `labels.json` into `model/` and PNGs into `assets/`.

2. **26-Alphabet Model ([train_alphabet_kaggle.ipynb](train_alphabet_kaggle.ipynb)):**
   - Imported `train_alphabet_kaggle.ipynb` into a second Kaggle notebook, attached **Datasets → `grassknoted/asl-alphabet`**, set **Accelerator → `GPU T4 x2`** and **Internet → ON**, and ran **Save Version → Save & Run All (Commit)**.
   - Extracted 21-hand landmarks for up to 1,000 images/letter, trained `AlphabetMLP` for `35` epochs, and placed `alphabet_model.pt` + `alphabet_labels.json` into `model/` and PNGs into `assets/`.

---

## 6. Windows Local Setup & Usage Guide

### Prerequisites
- Windows 10/11 with a webcam
- Python 3.10+ (tested on Python 3.14.7)
- [Ollama](https://ollama.com) installed locally with `llama3.2:3b` pulled (`ollama pull llama3.2:3b`)

### Installation
```powershell
git clone https://github.com/aksh0411/ASL_.git
cd ASL_

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

*(Download `sign_model.pt` and `alphabet_model.pt` from GitHub Releases into `aslTEST\model\`, or train your own with the two Kaggle notebooks. Google's `.task` landmarkers download automatically on first launch into `model\mediapipe_tasks\`.)*

### Run the App
1. Start the Ollama background service (open the Ollama tray app, or run `ollama serve` in another terminal).
2. Launch the webcam interpreter:
```powershell
.\.venv\Scripts\python.exe webcam_app.py
```

### Controls & Helpful Flags
| Key / Flag | What it does |
| :--- | :--- |
| **`Tab`** | Switch between **`WORDS`** (100 moving signs) and **`SPELL`** (`A–Z` fingerspelling) |
| **`Space` / `Enter`** | Commit spelled letters as a word and ask Ollama to rewrite the sentence now |
| **`M`** | Toggle camera mirror before MediaPipe (use `--no-mirror` to start unmirrored) |
| **`S`** | Manually swap `Left` ↔ `Right` hand slots (or `--wrist-match` to match via pose wrists) |
| **`C`** | Clear `Signs:` and `English:` |
| **`Backspace`** | Delete last letter (in `SPELL` mode) or last word |
| **`Q` / `Esc`** | Quit |

*Tip for low-FPS laptops:* Look at the `FPS:` counter in the top-right. In `WORDS` mode, set `--window-frames` roughly equal to `FPS × 1.0` (e.g., `.\.venv\Scripts\python.exe webcam_app.py --window-frames 12 --streak 3`).

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe tests/test_pipeline.py
```

---

## 7. Training Results

### 100-Word Model (`sign_model.pt`)
- **Dataset split:** Participant-disjoint `70 / 15 / 15` across 100 classes
- **Best Validation Accuracy:** `66.5%` (epoch 53)
- **Held-Out Test Accuracy (Unseen Signers):** **`71.2%`**

| Loss & Accuracy Curves (100 Words) | Confusion Matrix (100 Words) |
| :---: | :---: |
| ![Word Training Curves](assets/training_curves.png) | ![Word Confusion Matrix](assets/confusion_matrix.png) |

### 26-Alphabet Model (`alphabet_model.pt`)
- **Best Validation Accuracy:** `98.5%` (epoch 32)
- **Random-Split Test Accuracy:** **`97.4%`** *(see limitation below regarding burst frames)*

| Loss & Accuracy Curves (`A–Z`) | Confusion Matrix (`A–Z`) |
| :---: | :---: |
| ![Alphabet Training Curves](assets/alphabet_training_curves.png) | ![Alphabet Confusion Matrix](assets/alphabet_confusion_matrix.png) |

---

## 8. Known Limitations
1. **Isolated signs & manual mode switch:** `WORDS` expects ~1s isolated gestures with brief pauses between signs; `A–Z` uses a `Tab` mode switch rather than continuous CTC fingerspelling.
2. **Phone-vs-laptop domain gap:** `asl-signs` was recorded on vertical smartphone selfie cameras showing the full upper torso, whereas close laptop webcams often clip below the chest.
3. **Static `J` and `Z` + burst-frame test inflation:** `grassknoted/asl-alphabet` uses sequential burst photos from one room (inflating random-split test scores) and treats `J`/`Z` as static poses.

---

## 9. Project Structure
See [PROJECT_FILES_EXPLAINED.md](PROJECT_FILES_EXPLAINED.md) for a detailed function-by-function guide to every file in `aslTEST/`.
