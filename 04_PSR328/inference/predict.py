import argparse
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "../best_efficientnet_300_finetuned_v3.keras"
THRESHOLD = 0.54
CLASS_NAMES = ["HUMAN_EDITED", "AI_EDITED"]

def predict_image(image_path):
    model = tf.keras.models.load_model(MODEL_PATH)

    image = Image.open(image_path).convert("RGB")
    image = image.resize((300, 300))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    probability_ai = float(model.predict(image_array, verbose=0)[0][0])
    predicted_class = (
        "AI_EDITED" if probability_ai >= THRESHOLD else "HUMAN_EDITED"
    )

    print(f"Prediction: {predicted_class}")
    print(f"AI_EDITED probability: {probability_ai:.4f}")
    print(f"HUMAN_EDITED probability: {1 - probability_ai:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classify an image as AI_EDITED or HUMAN_EDITED."
    )
    parser.add_argument("image", help="Path to the input image")
    args = parser.parse_args()

    predict_image(args.image)
