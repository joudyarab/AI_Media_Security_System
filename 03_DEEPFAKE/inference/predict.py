
import argparse
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "../model.keras"
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.55

model = tf.keras.models.load_model(MODEL_PATH)

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    # Keep pixel values in the 0-255 range.
    # EfficientNetB0 applies its own internal preprocessing.
    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    score = float(model.predict(array, verbose=0)[0][0])
    label = "FAKE" if score >= THRESHOLD else "REAL"

    print(f"Prediction: {label}")
    print(f"FAKE score: {score:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to input image")
    args = parser.parse_args()
    predict_image(args.image)
