import cv2
import numpy as np
import tensorflow as tf
import winsound
import pyttsx3
import threading

# ---------------- Load Model ----------------
model = tf.keras.models.load_model("roadsign_model.h5")
class_names = ["CrossRoad", "NoEntry", "RoundAbout", "Uturn", "Winding", "stop"]

# ---------------- Init Voice Engine ----------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # voice speed

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------------- Camera ----------------
cap = cv2.VideoCapture(0)
IMG_SIZE = 96

CONFIDENCE_THRESHOLD = 0.85
CONFIRM_FRAMES = 5

stable_label = ""
stable_count = 0
alert_triggered = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = (img * 2.0) - 1.0  # 🔥 Match training preprocessing
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    confidence = prediction[0][class_index]

    if confidence > CONFIDENCE_THRESHOLD:
        label = class_names[class_index]

        if label == stable_label:
            stable_count += 1
        else:
            stable_label = label
            stable_count = 1
    else:
        stable_label = ""
        stable_count = 0
        alert_triggered = False

    if stable_count >= CONFIRM_FRAMES and not alert_triggered:

        # Show label
        cv2.putText(frame, f"{stable_label}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)

        # 🔔 Alarm
        winsound.Beep(1000, 500)

        # 📢 Voice Alert
        message = f"{stable_label} Sign Detected"
        threading.Thread(target=speak, args=(message,)).start()

        alert_triggered = True

    cv2.imshow("Road Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
