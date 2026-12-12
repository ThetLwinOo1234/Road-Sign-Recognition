import cv2
import numpy as np
import tensorflow as tf
import threading
import pyttsx3
import os

# Terminal logs များ ဖျောက်ထားရန်
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# 1. Voice Setup
engine = pyttsx3.init()
engine.setProperty('rate', 145)
is_speaking = False


def speak_label(text):
    global is_speaking
    try:
        is_speaking = True
        engine.say(text)
        engine.runAndWait()
    finally:
        is_speaking = False


# 2. Model Load & Class Setup
try:
    model = tf.keras.models.load_model("roadsign_model.h5")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# သင်၏ Model Train ထားသည့် အစီအစဉ်အတိုင်း တိကျစွာ သတ်မှတ်ထားခြင်း
class_names = ["CrossRoad", "NoEntry", "RoundAbout", "Uturn", "Winding", "Stop"]

cap = cv2.VideoCapture(0)

# Stability Variable များ (စစချင်း ဘာမှမပေါ်စေရန်)
detection_counter = 0
last_label = ""
STABILITY_FRAMES = 15  # ၁၅ ကြိမ်ဆက်တိုက်တူမှ စာပြမည်
CONFIDENCE_THRESHOLD = 0.98  # ၉၈% ထက်သေချာမှ အလုပ်လုပ်မည်

print("System Ready. Blank screen mode enabled.")
print("Waiting for sign detection...")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Image Preprocessing
    img_prep = cv2.resize(frame, (96, 96))
    img_prep = cv2.cvtColor(img_prep, cv2.COLOR_BGR2RGB)
    img_prep = img_prep.astype('float32') / 255.0
    img_input = (img_prep * 2.0) - 1.0
    img_input = np.expand_dims(img_input, axis=0)

    # Prediction
    prediction = model.predict(img_input, verbose=0)[0]
    class_index = np.argmax(prediction)
    confidence = prediction[class_index]

    # Error မတက်အောင် index စစ်ဆေးခြင်း
    if class_index < len(class_names):
        current_label = class_names[class_index].strip().upper()
    else:
        current_label = ""

    # --- စစချင်းဘာမှမပေါ်စေရန် Logic ---
    if confidence > CONFIDENCE_THRESHOLD:
        if current_label == last_label:
            detection_counter += 1
        else:
            detection_counter = 1
            last_label = current_label
    else:
        # ၉၈% အောက်ရောက်လျှင် သို့မဟုတ် ဆိုင်းဘုတ်မရှိလျှင် အကုန် Reset လုပ်မည်
        detection_counter = 0
        last_label = ""

    # ၁၅ ကြိမ် (၁ စက္ကန့်ခန့်) တည်ငြိမ်မှသာ UI နှင့် အသံ ထွက်လာမည်
    if detection_counter >= STABILITY_FRAMES:

        # RoundAbout အတွက် နာမည်ပြောင်းခြင်း
        display_name = "CROSSABOUT" if "ROUND" in last_label else last_label

        h, w, _ = frame.shape
        # UI Overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (w // 10, 30), (9 * w // 10, 130), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # စာသားတိကျစွာထုတ်ပြခြင်း
        cv2.putText(frame, f"SIGN: {display_name}", (w // 4, 80),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
        cv2.putText(frame, f"MATCH: {confidence * 100:.1f}%", (w // 4 + 10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # အသံထွက်စေခြင်း
        if not is_speaking:
            t = threading.Thread(target=speak_label, args=(f"{display_name} detected",), daemon=True)
            t.start()

    # Window ပြသခြင်း
    cv2.imshow("Final Road Sign Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()