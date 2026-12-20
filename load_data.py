import cv2
import os
import numpy as np

data = []
labels = []

dataset_path = "dataset"

categories = ["standing", "walking"]

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    label = categories.index(category)

    for filename in os.listdir(folder_path):

        image_path = os.path.join(folder_path, filename)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, (224, 224))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        data.append(image)

        labels.append(label)

data = np.array(data)
labels = np.array(labels)

print("Total Images:", len(data))
print("Total Labels:", len(labels))
print("Image Shape:", data.shape)
print("Labels Shape:", labels.shape)


from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training Images:", len(X_train))
print("Validation Images:", len(X_val))

print("Training Labels:", len(y_train))
print("Validation Labels:", len(y_val))

print("Standing Images:", np.sum(labels == 0))
print("Walking Images:", np.sum(labels == 1))