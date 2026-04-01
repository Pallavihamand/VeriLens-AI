import numpy as np
import cv2
from tensorflow.keras.models import load_model
from preprocessing.face_detection import detect_face

# Load trained model (use .keras if you saved in new format)
model = load_model("model/deepfake_model.h5")

# Image path
image_path = r"D:/project/OpenCV/output.jpg"

# Detect face
face = detect_face(image_path)

if face is not None:

    # Resize to model input size
    face = cv2.resize(face, (128, 128))

    # Normalize
    face = face / 255.0

    # Add batch dimension
    face = np.expand_dims(face, axis=0)

    # Predict
    prediction = model.predict(face)

    print("Prediction value:", prediction)

    if prediction[0][0] > 0.5:
        print("Fake Image Detected ❌")
    else:
        print("Real Image ✅")

else:
    print("No face detected")

