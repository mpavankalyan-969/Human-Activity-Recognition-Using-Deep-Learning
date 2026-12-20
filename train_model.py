import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

print("MobileNetV2 loaded successfully!")

from tensorflow.keras.layers import GlobalAveragePooling2D, Dense

from tensorflow.keras.models import Model

x = GlobalAveragePooling2D()(base_model.output)

output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

model.summary()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("Model compiled successfully!")

train_data = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=16,
    label_mode="binary",
    class_names=["standing", "walking"]
)

val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=16,
    label_mode="binary",
    class_names=["standing", "walking"]
)

print("Dataset loaded successfully!")

def preprocess(images, labels):
    images = tf.keras.applications.mobilenet_v2.preprocess_input(images)
    return images, labels

train_data = train_data.map(preprocess)
val_data = val_data.map(preprocess)

print("Image preprocessing completed!")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

print("Model training completed!")

model.save("activity_model.keras")

print("Model saved successfully!")

loss, accuracy = model.evaluate(val_data)

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy * 100, "%")