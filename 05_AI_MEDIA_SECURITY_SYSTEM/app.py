
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="AI Media Security",
    page_icon="🔍",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/psr328_model.keras",
        compile=False
    )

st.title("🔍 AI Media Security System")
st.write(
    "Detect whether a real image was edited manually "
    "or partially edited using AI."
)

st.info(
    "This model distinguishes HUMAN_EDITED and AI_EDITED images. "
    "It does not detect fully AI-generated or unedited images."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    w, h = image.size
    scale = min(300 / w, 300 / h)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (300, 300), (128, 128, 128))
    left = (300 - new_w) // 2
    top = (300 - new_h) // 2
    canvas.paste(image, (left, top))

    x = np.asarray(canvas, dtype=np.float32)[None, ...]

    if st.button("Analyze Image"):
        with st.spinner("Analyzing image..."):
            model = load_model()
            probability = float(model.predict(x, verbose=0)[0][0])

        human_probability = 1 - probability

        st.subheader("Analysis Results")
        st.metric("AI_EDITED probability", f"{probability:.2%}")
        st.metric("HUMAN_EDITED probability", f"{human_probability:.2%}")

        prediction = (
            "AI_EDITED" if probability >= 0.54
            else "HUMAN_EDITED"
        )

        st.success(f"Prediction: {prediction}")

        st.warning(
            "Experimental model: predictions are not proof of how an image was edited. "
            "The model may misclassify images."
        )
