import tensorflow as tf
import numpy as np

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load trained model
model = tf.keras.models.load_model("activity_model.keras")

# Load test image
img = image.load_img(
    "test_image.jpg",
    target_size=(224, 224)
)

# Convert image into an array
img_array = image.img_to_array(img)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Preprocess the image
img_array = preprocess_input(img_array)

# Predict activity
prediction = model.predict(img_array)

# Display prediction
print("Prediction value:", prediction[0][0])

if prediction[0][0] >= 0.5:
    print("Predicted Activity: Walking")
else:
    print("Predicted Activity: Standing")