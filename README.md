# DIGIT RECOGNIZER — Real-Time Webcam Digit Recognition

Recognizes handwritten digits (0–9) in real time using your webcam.
Detects and reads **multi-digit numbers** (e.g. holding up "42" returns "42").

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
python digit_recognizer.py
```

On first run, it will **train a CNN on MNIST** (~1–2 min) and save the model as
`mnist_cnn.keras`. Subsequent runs load the saved model instantly.

---

## Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save current frame as PNG |
| `M` | Toggle Single Digit ↔ Number mode |
| `C` | Toggle contour/threshold debug view |

---

## Tips for best recognition

- **Write on white paper with a dark pen** (high contrast)
- Hold the paper **flat and steady** in front of the camera
- Good lighting makes a big difference
- Keep digits **large** (>50px tall in frame)
- In **Number mode**, write multiple digits side-by-side — they're read left-to-right

---

## Architecture

```
CNN (trained on MNIST — 99%+ accuracy)
  Conv2D(32) → BN → Conv2D(32) → MaxPool → Dropout
  Conv2D(64) → BN → Conv2D(64) → MaxPool → Dropout
  Dense(256) → BN → Dropout → Softmax(10)

Detection pipeline:
  Webcam frame → Grayscale → GaussianBlur → Otsu Threshold
  → Find contours → Filter by size/aspect → Crop ROI
  → Preprocess to 28×28 → CNN inference → Display
```

---

## Files

```
digit_recognizer.py   — Main script
requirements.txt      — Dependencies
mnist_cnn.keras       — Trained model (created on first run)
```
