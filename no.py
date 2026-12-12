import cv2
import numpy as np
import tensorflow as tf
import threading
import pyttsx3
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ================= Voice Setup =================
engine = pyttsx3.init()
engine.setProperty('rate', 145)

def speak_label(text):
    engine.say(text)
    engine.runAndWait()

# ================= Load Model =================
MODEL_PATH = "roadsign_model.h5"

if not os.path.exists(MODEL_PATH):
    print("Model file not found!")
    exit()

model = tf.keras.models.load_model(MODEL_PATH)
IMG_HEIGHT = model.input_shape[1]
IMG_WIDTH = model.input_shape[2]

# ⚠ Training order must match dataset folders
class_names = ["CrossRoad", "NoEntry", "RoundAbout", "Uturn", "Winding", "Stop"]

# ================= Camera =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Camera not detected!")
    exit()

CONFIDENCE_THRESHOLD = 0.90
last_detected_label = ""

print("System Ready (One Voice per Sign Detection)")

# ================= Main Loop =================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------- Preprocess --------
    img = cv2.resize(frame, (IMG_WIDTH, IMG_HEIGHT))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    # -------- Prediction --------
    prediction = model.predict(img, verbose=0)[0]
    class_index = np.argmax(prediction)
    confidence = prediction[class_index]

    label = ""
    if class_index < len(class_names):
        label = class_names[class_index].upper()

    # -------- Instant Show --------
    if confidence > CONFIDENCE_THRESHOLD:

        h, w, _ = frame.shape

        # Draw overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (w//10, 30), (9*w//10, 120), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Display sign
        cv2.putText(frame, f"SIGN: {label}",
                    (w//4, 75),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.2,
                    (255, 255, 255),
                    2)

        cv2.putText(frame, f"MATCH: {confidence*100:.1f}%",
                    (w//4 + 10, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2)

        # -------- Speak Label only when new sign detected --------
        if label != last_detected_label:
            last_detected_label = label
            threading.Thread(
                target=speak_label,
                args=(f"{label} detected",),
                daemon=True
            ).start()
    else:
        # Reset last_detected_label when no sign detected
        last_detected_label = ""

    # Show frame
    cv2.imshow("Road Sign Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()