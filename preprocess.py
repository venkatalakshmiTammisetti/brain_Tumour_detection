import cv2
import numpy as np

IMG_SIZE = 224


def crop_brain(image):
    """Crop an RGB MRI image to its largest bright region."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return image[y:y + h, x:x + w]


def preprocess_image(image):
    image = cv2.resize(crop_brain(image), (IMG_SIZE, IMG_SIZE))
    return image.astype("float32") / 255.0
