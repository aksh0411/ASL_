# ASL Sign-to-Sentence AI — Easy Step-by-Step Guide

Welcome! This folder (`aslTEST/`) gives you everything you need to **train a real PyTorch AI model** on sign language, run it **live on your Windows laptop webcam** to build sentences, make a **demo GIF**, and publish a portfolio-ready project on **GitHub**.

---

## What is inside `aslTEST/`?

| File | What it does (in plain English) |
| :--- | :--- |
| `README.md` | GitHub front page with flow diagram, results, quickstart, and limitations. |
| `NEXT_STEPS_100WORDS_AND_ALPHABET.md` | Roadmap for scaling to **100 ASL words + 26 alphabets (A–Z)** on Kaggle. |
| `.archify/.../asl-pipeline.html` | Interactive HTML architecture & data-flow diagram you can open in any browser. |
| `PROJECT_FILES_EXPLAINED.md` | Detailed breakdown of every file's role, code type, functions, and data flow. |
| `train_asl_kaggle.ipynb` | Upload this to Kaggle to train v2 (50 ASL words + face/chin/mouth landmarks) on free GPU. |
| `asl_features.py` | Turns hand + pose + 16 face dots into centered numbers (`32 frames × 192` or `144` v1). |
| `asl_model.py` | The PyTorch neural network (**Conv1D + Bidirectional LSTM**) that learns movement over time. |
| `sentence_builder.py` | Stops flickering predictions and turns signed words into a smooth word list on screen. |
| `ollama_polisher.py` | Background client calling local Ollama (`llama3.2:3b`) to turn ASL glosses into natural English. |
| `webcam_app.py` | Live Windows webcam app with MediaPipe Hand/Pose/Face + Ollama sentence bar. |
| `requirements.txt` | Python packages needed on your Windows laptop to run `webcam_app.py`. |
| `tests/test_pipeline.py` | Automated tests to verify features, model, sentence builder, and Ollama integration. |

---

## How the AI works (Big Picture)

```text
Webcam Video (30 fps)
   │
   ▼  MediaPipe extracts 64 3D dots per frame (42 hand + 6 arm/shoulder + 16 face/chin/mouth)
Normalized Coordinates (64 × 3 = 192 numbers/frame)
   │
   ▼  Keep a rolling window of the last 32 frames (~1 second of motion)
Conv1D + Bidirectional LSTM (your trained PyTorch model)
   │
   ▼  Debouncer checks: confidence >= 80% for 6 frames in a row
SentenceBuilder  ──►  "HELLO PLEASE WATER"
   │
   ▼  Local Ollama (llama3.2:3b, non-blocking background thread on pause / Spacebar)
Natural English  ──►  "Hello, could I please have some water?"
```

**Why this works so well:**
- The model **does NOT look at your bedroom wall or shirt color**—it only sees normalized hand & shoulder coordinates.
- You do **NOT** film 800 videos manually—we train on Google's public **Isolated Sign Language Recognition** dataset on Kaggle, which already has the MediaPipe landmarks extracted!

---

## Step 1: Kaggle Training (Completed — v2 100 Words + 26 Alphabets!)

Both Kaggle models are trained and saved locally:
- **Word Model (`model/sign_model.pt`):** `100` ASL signs (`input_dim=192`, `hidden_dim=256`, `seq_len=32`), **`66.5%` val accuracy** (epoch 53) and **`71.2%` test accuracy** on unseen signers (`assets/confusion_matrix.png`). See `model/labels.json` for the full 100-word list.
- **Alphabet Model (`model/alphabet_model.pt`):** `26` letters `A–Z` (`input_dim=63` pixel-scaled hand landmarks), **`98.5%` val accuracy** (epoch 32) and **`97.4%` random-split accuracy** (`assets/alphabet_confusion_matrix.png`).

---

## Step 2: Windows Laptop Setup (Completed!)

All required files are placed cleanly and verified:
- `model/sign_model.pt`, `model/labels.json`, `model/alphabet_model.pt`, `model/alphabet_labels.json`
- `model/mediapipe_tasks/` (`hand_landmarker.task`, `pose_landmarker_lite.task`, `face_landmarker.task`)
- `assets/training_curves.png`, `assets/confusion_matrix.png`, `assets/alphabet_training_curves.png`, `assets/alphabet_confusion_matrix.png`
- `.venv/` — Python packages already installed and tested (`11/11` tests passing)

*(If someone clones your repo fresh on another PC, they just run:)*
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Step 3: Run Live on Your Webcam & Build Sentences (Do This Next!)

Open PowerShell inside `c:\Users\aksh7\Documents\personal_llm\aslTEST` and run:

```powershell
cd c:\Users\aksh7\Documents\personal_llm\aslTEST
.\.venv\Scripts\python.exe webcam_app.py
```

**How to sign a sentence cleanly:**
1. Stand/sit so your upper body and hands fit inside the **portrait box** shown on screen (the box turns green when MediaPipe sees your hand).
2. Perform **one sign** smoothly for ~1 second (for example: **`"hello"`**).
3. Drop your hands briefly (or pause) so the word locks in, then sign the next word (**`"please"`** → **`"water"`** or **`"drink"`** → **`"thankyou"`**).
4. **Keyboard shortcuts:**
   - `Space` or `Enter` — Ask Ollama (`llama3.2:3b`) to rewrite the current signs into natural English immediately (it also auto-rewrites 1.5s after you drop your hands)
   - `M` — Toggle camera mirror before MediaPipe (auto-corrects HandLandmarker `L`/`R`)
   - `S` — Manually swap Left/Right hand slots if needed
   - `C` — Clear both lines
   - `Backspace` — Delete the last word
   - `Q` or `Esc` — Quit

*(Tip: Watch the **`FPS:`** counter in the top-right of the webcam window. You can tune speed/responsiveness with `--window-frames 14 --streak 3 --smooth 3 --face-stride 3` or switch Ollama models via `--ollama-model friend15:latest` / `--no-ollama`.)*

---

## Step 4: Make Your Demo GIF for GitHub

1. Download **ScreenToGif** (free, portable Windows app) or record with Windows Game Bar (`Win + G`) / OBS.
2. Start `python webcam_app.py` and sign 3–4 words in a row so the sentence builds across the top bar.
3. Record **10–15 seconds** of the webcam window and save it as:
   ```text
   personal_llm/aslTEST/assets/demo.gif
   ```

---

## Step 5: Post It on GitHub (Recommended `README.md` Layout)

Create a new GitHub repo (e.g. `asl-sentence-translator`) containing the `aslTEST/` files (**not** `.venv/`—add `.venv/` to `.gitignore`), and structure your `README.md` like this:

1. **Title + 1-sentence summary** + **`![Live Demo](assets/demo.gif)`** right at the top.
2. **How It Works:** Explain MediaPipe 48-landmark normalization (`144` features/frame × `32` frames) + your Conv1D-BiLSTM model + sliding-window sentence debouncer.
3. **Dataset & Honest Evaluation:**
   - Trained on an 18-word subset (`6,877` sequences) of Google's Isolated Sign Language Recognition dataset, achieving **`78.7%` test accuracy** on unseen signers.
   - Split by **`participant_id`** (not random rows) so test accuracy measures **unseen signers**.
   - Embed `![Training Curves](assets/training_curves.png)` and `![Confusion Matrix](assets/confusion_matrix.png)`.
4. **Run Locally:** The 3 PowerShell commands from Step 2 & Step 3.
5. **Known Limitations (shows real engineering maturity!):**
   - Recognizes **isolated signs** one at a time (requires a short pause between words), not continuous ASL grammar.
   - Smartphone selfie camera data vs. laptop webcam framing (mitigated using our 3:4 center crop + shoulder-width normalization).
