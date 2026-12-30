import os
import numpy as np
import tensorflow as tf
import gradio as gr
from PIL import Image

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "genimage_mobilenet_finetuned.keras"
)

model = tf.keras.models.load_model(MODEL_PATH)

def classify_image(image):
    image = np.array(image.convert("RGB"), dtype=np.float32)
    image = tf.image.resize(image, (160, 160), method="bilinear")
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    image = tf.expand_dims(image, axis=0)

    probability = float(model.predict(image, verbose=0)[0][0])

    return {
        "REAL - Human Image": 1 - probability,
        "FAKE - AI Generated": probability
    }

demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Label(num_top_classes=2, label="Detection Result"),
    title="AI Media Security System - GenImage",
    description="Upload an image to check whether it is REAL or AI Generated."
)

if __name__ == "__main__":
    demo.launch()
