import os
import cv2
import numpy as np
from preprocessing.face_detection import detect_face

IMAGE_SIZE = 224

def load_dataset(dataset_path):
    images = []
    labels = []

    
    real_path = os.path.join(dataset_path, "real")
    for img_name in os.listdir(real_path):
        img_path = os.path.join(real_path, img_name)
        face = detect_face(img_path)

        if face is not None:
            face = face / 255.0   
            images.append(face)
            labels.append(0)

    
    fake_path = os.path.join(dataset_path, "fake")
    for img_name in os.listdir(fake_path):
        img_path = os.path.join(fake_path, img_name)
        face = detect_face(img_path)

        if face is not None:
            face = face / 255.0   
            images.append(face)
            labels.append(1)

    return np.array(images), np.array(labels)
