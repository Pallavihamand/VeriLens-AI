import cv2

# Load Haar Cascade once (efficient)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def detect_face(image):
    """
    Detects a face from an image array.
    Returns cropped face if detected,
    otherwise returns None.
    """

    if image is None:
        return None

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    # If no face found
    if len(faces) == 0:
        return None

    # Take first detected face
    x, y, w, h = faces[0]
    face = image[y:y+h, x:x+w]

    return face
