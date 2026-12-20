import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load trained model
model = load_model("activity_model.keras")

# Class names
class_names = ["Standing", "Walking"]

# Open video
cap = cv2.VideoCapture("test_video2.mp4")

if not cap.isOpened():
    raise FileNotFoundError("Video file not found")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Resize frame
    img = cv2.resize(frame, (224, 224))

    # BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert to float
    img = np.array(img, dtype=np.float32)

    # Preprocess image
    img = preprocess_input(img)

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img, verbose=0)

    # Get predicted activity
    if prediction.shape[-1] == 1:
        predicted_class = int(prediction[0][0] >= 0.5)
    else:
        predicted_class = np.argmax(prediction[0])

    activity = class_names[predicted_class]

    # Display activity
    cv2.putText(
        frame,
        "Activity: " + activity,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Human Activity Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()