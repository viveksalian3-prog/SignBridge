# SignBridge – Static & Dynamic ISL Gesture Communication Assistant

**SignBridge** is a CPU-only, lightweight sign gesture communication assistant built on Python, OpenCV, MediaPipe Hands, NumPy, Scikit-learn, and Dynamic Time Warping (DTW) with Mamdani fuzzy logic decision layers.

It supports **two independent recognition pipelines**:
1. **Static Recognition** (preserved from original HGRS): 11 static hand gestures classified by Random Forest + Mamdani Fuzzy Logic + rule-based phrase formatting + offline speech output.
2. **Dynamic ISL Recognition (New)**: Isolated dynamic Indian Sign Language (ISL) word recognition (configurable vocabulary, defaulting to `eat`, `milk`, `more`) using 3D wrist/scale-normalized MediaPipe sequences, memory-conscious DTW template matching, and a fuzzy decision layer (`ACCEPT` / `RETRY` / `REJECT`).

> **Scope Note:** SignBridge recognizes only the limited static gesture classes in `data/` and the isolated dynamic ISL signs recorded under `data/dynamic/`. It does **not** claim complete Indian Sign Language (ISL) sentence translation. Always verify authentic ISL signs against an official ISLRTC dictionary or knowledgeable ISL signer before recording dynamic templates.

---

## System Architecture

```mermaid
flowchart LR
    CAM["Webcam (640x480)<br/>OpenCV"] --> MP["MediaPipe Hands<br/>(Video Tracking Mode)"]
    MP -->|"Static Mode"| SF["42 / 70 Geometric Features"]
    SF --> RF["Random Forest (300 Trees)<br/>predict_proba()"]
    RF --> SFZ["Static Fuzzy Engine<br/>(Confidence + Stability)"]
    SFZ --> OUT["Output / Sentence Builder<br/>+ Offline TTS"]

    MP -->|"Dynamic ISL Mode"| DF["3D Wrist & Scale Normalized<br/>Sequence + Velocity (84D)"]
    DF --> DTW["DTW Template Matcher<br/>(O(M) 2-Row DP)"]
    DTW --> DFZ["Dynamic Fuzzy Engine<br/>(Distance + Margin + Quality)"]
    DFZ -->|"ACCEPT / RETRY / REJECT"| OUT
```

---

## Project Structure

```text
HGRS/
├── data/
│   ├── *.pickle                   # 11 static gesture datasets (1,650 samples)
│   └── dynamic/                   # Dynamic ISL .npz sequences per sign
│       ├── eat/
│       ├── milk/
│       └── more/
├── dynamic/
│   ├── __init__.py
│   ├── landmark_features.py       # 3D wrist-relative, scale-normalized + temporal features (84D)
│   ├── collect_sequences.py       # Webcam sequence recorder (.npz) with ISL verification
│   ├── dtw_engine.py              # O(M) DTW matcher + Leave-One-Out threshold calibration
│   ├── dynamic_inference.py       # DynamicGestureRecognizer + OpenCV CLI
│   └── evaluate.py                # Disjoint train/test & LOO dynamic evaluator
├── models/
│   └── model.p                    # Trained static Random Forest model
├── src/
│   ├── collect_data.py            # Static webcam collector
│   ├── dataset.py                 # Static 42/70 feature extractor & block loader
│   ├── train_model.py             # Reproducible static training & 4-fold block CV
│   ├── fuzzy_engine.py            # Static FuzzyGestureEngine + DynamicFuzzyEngine
│   ├── inference.py               # Static GestureRecognizer + CLI
│   ├── sentence_builder.py        # Sentence buffer + rule-based phrase formatter
│   └── speech_engine.py           # Non-blocking offline Windows SAPI5 / pyttsx3 TTS
├── ui/
│   └── app.py                     # Unified Tkinter GUI (Static + Dynamic ISL modes)
├── fuzzy_engine.py                # Root re-export of static & dynamic fuzzy engines
├── results/
│   ├── confusion_matrix.png
│   └── evaluation.json
├── run_signbridge.bat             # Launch unified GUI (Static + Dynamic ISL)
├── run_collect_dynamic.bat        # Collect dynamic ISL sequences
├── run_dynamic.bat                # Run standalone Dynamic ISL CLI
├── run_collect.bat                # Collect static samples
├── run_train.bat                  # Retrain static Random Forest
├── run_inference.bat              # Run standalone Static CLI
├── requirements.txt
└── README.md
```

---

## Installation (CPU-Only, Windows / Intel i5 Friendly)

```bash
pip install -r requirements.txt
```

On this machine where `python` is not on global `PATH`, invoke Python 3.12 directly:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" ui/app.py
```

---

## Exact Commands & Batch Launchers

### 1. Unified Desktop GUI (Static + Dynamic ISL)
* **Double-click:** `run_signbridge.bat`
* **Command:**
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" ui/app.py
  ```
  Switch between **Static Recognition** and **Dynamic ISL Recognition** using the mode bar at the top. In Dynamic ISL mode, use **Start Recording** → perform one isolated sign → **Stop Recording** to classify via DTW + Fuzzy Logic.

### 2. Dynamic ISL Data Collection (`.npz` sequences)
* **Double-click:** `run_collect_dynamic.bat`
* **Command (example for `eat`, `milk`, `more`):**
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" dynamic/collect_sequences.py --label eat --samples 5
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" dynamic/collect_sequences.py --label milk --samples 5
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" dynamic/collect_sequences.py --label more --samples 5
  ```
  Controls: `R` or `Space` to start recording, `S` or `Space` to stop & save, `C` to discard, `Q` to quit. Collect at least **4–5 recordings per sign** (ideally across varied speeds/angles) after verifying the authentic ISL gesture.

### 3. Dynamic ISL Threshold Calibration & Evaluation
* **Calibrate DTW rejection threshold** (`models/dtw_config.json`):
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -c "from dynamic.dtw_engine import DTWMatcher; m = DTWMatcher(); print(m.calibrate_threshold())"
  ```
* **Evaluate held-out dynamic recordings** (`results/dynamic_evaluation.json`):
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" dynamic/evaluate.py
  ```
  *(Use `--loo` for Leave-One-Out evaluation when you have 2–3 samples per class.)*

### 4. Standalone Dynamic ISL CLI
* **Double-click:** `run_dynamic.bat`
* **Command:**
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" dynamic/dynamic_inference.py
  ```

### 5. Static Recognition (Preserved)
* **Collect static samples:** `run_collect.bat` or `src/collect_data.py`
* **Train static Random Forest:** `run_train.bat` or `src/train_model.py --feature-mode extended --split-mode group`
* **Evaluate static models:** `src/train_model.py --evaluate`
* **Static CLI inference:** `run_inference.bat` or `src/inference.py`

---

## Fuzzy Decision Layers (`fuzzy_engine.py` / `src/fuzzy_engine.py`)

### Static Fuzzy Logic (`FuzzyGestureEngine`)
Combines Random Forest probability (`Low`, `Medium`, `High`) and 8-frame temporal stability (`Low`, `Medium`, `High`) via a 9-rule Mamdani FIS into `Accept gesture`, `Wait for stable prediction`, or `Reject gesture`.

### Dynamic ISL Fuzzy Logic (`DynamicFuzzyEngine`)
Separates decision-making from DTW matching without treating DTW distance as a probability:
1. **Normalized DTW Distance Ratio** (`distance / threshold`): `Close`, `Borderline`, `Far`
2. **Relative Separation Margin** (`(second_best - best) / best`): `Ambiguous`, `Moderate`, `Clear`
3. **Sequence Quality** (valid-frame coverage, gap continuity, duration, motion energy): `Poor`, `Fair`, `Good`

27-rule Mamdani aggregation + Centroid defuzzification outputs:
* **`ACCEPT`** (`score >= 65`): sufficiently reliable match → adds isolated ISL word to output.
* **`RETRY`** (`38 <= score < 65`): borderline distance or small margin between top-2 signs → prompts user to repeat.
* **`REJECT`** (`score < 38`): poor tracking quality or clearly unmatched gesture → outputs `UNKNOWN`.

---

## Evaluation Results

### Static 11-Class Dataset (Measured via 4-Fold `StratifiedGroupKFold`, 1,650 Samples)
Classes: `Dislike`, `Good Job`, `Hi`, `How`, `Luck`, `Ok`, `Peace`, `Rock`, `You`, `hello`, `looser` (`results/evaluation.json`).

| Variant | Evaluated Samples | Accuracy | Macro F1 | Mean CPU Latency |
| :--- | :---: | :---: | :---: | :---: |
| Baseline RF (42 features, raw) | 1,650 | 95.39% | 0.9534 | 7.51 ms |
| Baseline RF + Fuzzy (Accepted) | 1,303 (78.97% cov.) | **99.77%** | 0.9979 | 7.66 ms |
| Extended RF (70 features, mirror-aug, raw) | 1,650 | 97.58% | 0.9749 | 11.46 ms |
| Extended RF + Fuzzy (Accepted) | 1,357 (82.24% cov.) | **99.93%** | 0.9989 | 11.64 ms |

![SignBridge Confusion Matrices](results/confusion_matrix.png)

### Dynamic ISL Evaluation
Dynamic ISL templates in `data/dynamic/{eat,milk,more}/` are currently empty until you record your authentic ISL sequences with `run_collect_dynamic.bat`. Once recorded, run `dynamic/evaluate.py` to generate genuine held-out accuracy and latency metrics in `results/dynamic_evaluation.json`.
