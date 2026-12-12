import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

MODEL_CANDIDATES = ("roadsign_model.keras", "roadsign_model.h5")
LABELS_FILE = Path("class_names.json")
DEFAULT_CLASS_NAMES = ["CrossRoad", "NoEntry", "RoundAbout", "Uturn", "Winding", "stop"]

# -------- Stability Settings --------
CONFIDENCE_THRESHOLD = 0.85
CONFIRM_FRAMES = 5


def load_model_and_labels():
    model_path = next((path for path in MODEL_CANDIDATES if Path(path).exists()), None)
    if model_path is None:
        raise FileNotFoundError("No trained model found. Expected roadsign_model.keras or roadsign_model.h5.")

    model = tf.keras.models.load_model(model_path)

    if LABELS_FILE.exists():
        class_names = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    else:
        class_names = DEFAULT_CLASS_NAMES
        print("Warning: class_names.json not found, using fallback labels.")

    print(f"Loaded model: {model_path}")
    print(f"Class names: {class_names}")
    return model, class_names


model, class_names = load_model_and_labels()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to open webcam.")

input_shape = model.input_shape
img_height = int(input_shape[1]) if input_shape[1] else 96
img_width = int(input_shape[2]) if input_shape[2] else 96

stable_label = ""
stable_count = 0
stable_confidence = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.resize(frame, (img_width, img_height))
    image = image.astype(np.float32) / 255.0
    image = np.expand_dims(image, axis=0)

    prediction = model.predict(image, verbose=0)
    class_index = int(np.argmax(prediction))
    confidence = float(prediction[0][class_index])

    if confidence >= CONFIDENCE_THRESHOLD:
        label = class_names[class_index] if class_index < len(class_names) else f"class_{class_index}"

        if label == stable_label:
            stable_count += 1
        else:
            stable_label = label
            stable_count = 1

        stable_confidence = confidence
    else:
        stable_label = ""
        stable_count = 0
        stable_confidence = 0.0

    if stable_count >= CONFIRM_FRAMES:
        cv2.putText(
            frame,
            f"{stable_label} ({stable_confidence * 100:.1f}%)",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Road Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
