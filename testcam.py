import cv2
import numpy as np
from keras.models import load_model

# Load trained model
model = load_model("my_model.keras")

# class (GTSRB: 43 class)
num_classes = 43

def preprocess(image):
    image = cv2.resize(image, (30, 30))
    image = image / 255.0
    image = np.expand_dims(image, axis=0)
    return image

class_names = [f'Biển {i}' for i in range(num_classes)]

# start up webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Không thể truy cập webcam.")
    exit()

print("Nhấn Q để thoát.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Không lấy được khung hình.")
        break

    h, w, _ = frame.shape
    center = frame[h//2-64:h//2+64, w//2-64:w//2+64]

    try:
        input_img = preprocess(center)
        pred = model.predict(input_img)
        class_id = np.argmax(pred)
        confidence = np.max(pred)

        label = f"{class_names[class_id]} ({confidence*100:.1f}%)"
        cv2.putText(frame, label, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.rectangle(frame, (w//2-64, h//2-64), (w//2+64, h//2+64), (0, 255, 0), 2)
    except:
        pass

    cv2.imshow("Traffic Sign Detection (Press Q to quit)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
