import os
import cv2
import numpy as np
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from .cnn_model import create_cnn_model

DATASET_PATH = "dataset"
IMG_SIZE = 224

X = []
y = []

# ------------------ Load Dataset ------------------
for label, folder in enumerate(["real", "fake"]):
    folder_path = os.path.join(DATASET_PATH, folder)

    for file in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = preprocess_input(img)   # MobileNet preprocessing

        X.append(img)
        y.append(label)

X = np.array(X)
y = np.array(y)

X, y = shuffle(X, y, random_state=42)

print("Dataset Loaded:", X.shape)

# ------------------ Train-Test Split ------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # keeps real/fake balance equal
)

# ------------------ Data Augmentation ------------------
train_datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(
    X_train, y_train,
    batch_size=32
)

val_generator = val_datagen.flow(
    X_val, y_val,
    batch_size=32,
    shuffle=False
)

# ------------------ Model ------------------
model = create_cnn_model()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# ------------------ Training ------------------
history = model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    callbacks=[early_stop]
)

# ------------------ Evaluation ------------------
y_pred_prob = model.predict(X_val)
y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

print("\nClassification Report:")
print(classification_report(y_val, y_pred))

# ------------------ Save Model ------------------
model.save("model/deepfake_model.keras")

print("Model trained and saved successfully!")