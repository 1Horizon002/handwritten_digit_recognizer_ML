"""
Real-Time Handwritten Digit Recognition via Webcam
====================================================
Uses a CNN trained on MNIST for digit recognition.
Supports recognizing single digits OR full multi-digit numbers.

Controls:
  Q / ESC  — Quit
  S        — Save current frame
  M        — Toggle mode (single digit / number detection)
  C        — Toggle contour debug view
"""

import cv2
import numpy as np
import os
import time
import sys


# ─────────────────────────────────────────────
#  Try importing tensorflow; fall back gracefully
# ─────────────────────────────────────────────
try:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mnist_cnn.keras")


# ─────────────────────────────────────────────
#  Build & train CNN on MNIST
# ─────────────────────────────────────────────
def build_and_train_model():
    print("[INFO] Loading MNIST dataset...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test  = x_test.astype("float32")  / 255.0
    x_train = x_train[..., np.newaxis]
    x_test  = x_test[..., np.newaxis]

    print("[INFO] Building CNN model...")
    model = keras.Sequential([
        keras.layers.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),

        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        keras.layers.BatchNormalization(),
        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D((2, 2)),
        keras.layers.Dropout(0.25),

        keras.layers.Flatten(),
        keras.layers.Dense(256, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(10, activation='softmax'),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("[INFO] Training model (this takes ~1-2 min)...")
    callbacks = [
        keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
    ]
    model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=15,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[INFO] Test accuracy: {acc*100:.2f}%")
    model.save(MODEL_PATH)
    print(f"[INFO] Model saved to {MODEL_PATH}")
    return model


def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading existing model from {MODEL_PATH}")
        return keras.models.load_model(MODEL_PATH)
    return build_and_train_model()


# ─────────────────────────────────────────────
#  Image preprocessing
# ─────────────────────────────────────────────
def preprocess_digit(roi):
    """Convert a cropped digit ROI to MNIST-style 28x28 input."""
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Add padding
    h, w = thresh.shape
    pad = int(max(h, w) * 0.2)
    thresh = cv2.copyMakeBorder(thresh, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    # Resize to 28x28
    img = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)
    img = img.astype("float32") / 255.0
    img = img.reshape(1, 28, 28, 1)
    return img


def find_digit_contours(frame):
    """Find contours that look like handwritten digits."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digit_contours = []
    h_frame, w_frame = frame.shape[:2]

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        aspect = w / float(h)

        # Filter: reasonable size and shape for a digit
        if (area > 800
                and h > 40
                and h < h_frame * 0.85
                and aspect > 0.1
                and aspect < 3.0):
            digit_contours.append((x, y, w, h))

    # Sort left to right (for multi-digit number reading)
    digit_contours.sort(key=lambda c: c[0])
    return digit_contours, thresh


# ─────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────
ACCENT   = (0, 245, 160)   # green
ACCENT2  = (255, 212, 0)   # yellow
RED      = (50,  80, 255)
WHITE    = (240, 240, 250)
DARK     = (15,  15,  25)
GRAY     = (100, 100, 120)


def draw_overlay(frame, detections, mode, fps, show_contours, thresh_frame=None):
    """Draw all UI overlays on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 52), DARK, -1)
    cv2.addWeighted(bar, 0.75, frame, 0.25, 0, frame)

    # Title
    cv2.putText(frame, "DIGIT RECOGNIZER", (12, 33),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, ACCENT, 1, cv2.LINE_AA)

    # FPS
    fps_str = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_str, (w - 110, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, GRAY, 1, cv2.LINE_AA)

    # Mode indicator
    mode_str = f"MODE: {'NUMBER' if mode == 'number' else 'SINGLE DIGIT'}"
    cv2.putText(frame, mode_str, (w // 2 - 90, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, ACCENT2, 1, cv2.LINE_AA)

    # Bottom controls bar
    ctrl = frame.copy()
    cv2.rectangle(ctrl, (0, h - 38), (w, h), DARK, -1)
    cv2.addWeighted(ctrl, 0.75, frame, 0.25, 0, frame)
    hints = "[Q] Quit   [S] Save   [M] Toggle Mode   [C] Contours"
    cv2.putText(frame, hints, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRAY, 1, cv2.LINE_AA)

    # Draw each detection
    for (x, y, bw, bh, digit, conf, probs) in detections:
        color = ACCENT if conf > 0.85 else ACCENT2 if conf > 0.60 else RED

        # Bounding box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)

        # Corner accents
        cl = 12  # corner length
        thick = 2
        for px, py, dx, dy in [(x, y, 1, 1), (x+bw, y, -1, 1), (x, y+bh, 1, -1), (x+bw, y+bh, -1, -1)]:
            cv2.line(frame, (px, py), (px + dx*cl, py), color, thick)
            cv2.line(frame, (px, py), (px, py + dy*cl), color, thick)

        # Label background
        label = f"{digit}  {conf*100:.0f}%"
        lw, lh = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0]
        ly = max(y - 8, lh + 8)
        lbg = frame.copy()
        cv2.rectangle(lbg, (x - 2, ly - lh - 6), (x + lw + 6, ly + 4), DARK, -1)
        cv2.addWeighted(lbg, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, label, (x + 2, ly),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2, cv2.LINE_AA)

        # Mini confidence bar (top-2 inside box if space)
        if bh > 80:
            bar_y = y + bh - 30
            bar_w = min(bw - 10, 120)
            cv2.rectangle(frame, (x + 4, bar_y), (x + 4 + bar_w, bar_y + 10), (40, 40, 50), -1)
            fill = int(bar_w * conf)
            cv2.rectangle(frame, (x + 4, bar_y), (x + 4 + fill, bar_y + 10), color, -1)

    # Multi-digit number display
    if mode == 'number' and detections:
        number_str = "".join(str(d[4]) for d in detections)
        ns_w, ns_h = cv2.getTextSize(number_str, cv2.FONT_HERSHEY_DUPLEX, 2.2, 3)[0]
        nx = w // 2 - ns_w // 2
        ny = h - 55
        nbg = frame.copy()
        cv2.rectangle(nbg, (nx - 14, ny - ns_h - 10), (nx + ns_w + 14, ny + 10), DARK, -1)
        cv2.addWeighted(nbg, 0.8, frame, 0.2, 0, frame)
        cv2.putText(frame, number_str, (nx, ny),
                    cv2.FONT_HERSHEY_DUPLEX, 2.2, ACCENT, 3, cv2.LINE_AA)
        cv2.putText(frame, "DETECTED NUMBER:", (nx, ny - ns_h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRAY, 1, cv2.LINE_AA)

    # Contour debug view (inset top-right)
    if show_contours and thresh_frame is not None:
        th_small = cv2.resize(thresh_frame, (160, 120))
        th_color = cv2.cvtColor(th_small, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(th_color, (0, 0), (159, 119), ACCENT, 1)
        cv2.putText(th_color, "THRESH", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ACCENT, 1)
        frame[58:178, w-165:w-5] = th_color

    return frame


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
def main():
    if not TF_AVAILABLE:
        print("[ERROR] TensorFlow is not installed.")
        print("  Run:  pip install tensorflow")
        sys.exit(1)

    model = load_or_train_model()

    # Open webcam
    print("[INFO] Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Try camera index 1 or check permissions.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    mode = 'number'       # 'single' or 'number'
    show_contours = False
    frame_count  = 0
    fps          = 0.0
    fps_time     = time.time()
    save_count   = 0

    print("[INFO] Webcam ready. Controls: Q=Quit  S=Save  M=Mode  C=Contours")
    print("[INFO] Show digits to the camera (white paper, dark pen recommended).")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed, retrying...")
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)  # Mirror
        frame_count += 1

        # FPS
        if frame_count % 15 == 0:
            now = time.time()
            fps = 15.0 / max(now - fps_time, 1e-6)
            fps_time = now

        # Find contours
        digit_boxes, thresh = find_digit_contours(frame)

        # Run inference on each detected region
        detections = []
        for (x, y, bw, bh) in digit_boxes:
            roi = frame[y:y+bh, x:x+bw]
            if roi.size == 0:
                continue
            try:
                inp = preprocess_digit(roi)
                probs = model.predict(inp, verbose=0)[0]
                digit = int(np.argmax(probs))
                conf  = float(probs[digit])
                if conf > 0.40:  # minimum confidence threshold
                    detections.append((x, y, bw, bh, digit, conf, probs))
            except Exception as e:
                pass

        # In single-digit mode, keep only the largest/most confident
        if mode == 'single' and detections:
            detections = [max(detections, key=lambda d: d[5])]

        # Draw overlays
        frame = draw_overlay(frame, detections, mode, fps, show_contours, thresh)

        cv2.imshow("DIGIT RECOGNIZER", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # Q or ESC
            break
        elif key == ord('s'):
            fname = f"capture_{save_count:03d}.png"
            cv2.imwrite(fname, frame)
            print(f"[INFO] Saved {fname}")
            save_count += 1
        elif key == ord('m'):
            mode = 'single' if mode == 'number' else 'number'
            print(f"[INFO] Mode: {mode.upper()}")
        elif key == ord('c'):
            show_contours = not show_contours

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()
