
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from pathlib import Path

# Get the directory where app.py is located
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "mnv2_finetuned.keras"
CONFIG_PATH = BASE_DIR / "model_config.json"

st.set_page_config(
    page_title="CityClean Vision",
    page_icon="♻️"
)


@st.cache_resource
def load_model_and_config():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    return model, cfg


model, cfg = load_model_and_config()

CLASS_NAMES = cfg["class_names"]

# Display name adjustments
DISPLAY_NAMES = {
    "trash waste": "Miscellaneous"
}

THRESHOLD = cfg.get("threshold", 0.6)
SIZE = cfg.get("input_size", 224)

st.title("♻️ CityClean Vision: Waste Classifier")

st.write(
    "Fine-tuned MobileNetV2 trained on CityClean Vision "
    "(12 waste classes). Shows 'Not sure' when confidence "
    "is below 60%. Trained on dataset photos, so results "
    "on real phone photos may be less accurate."
)

file = st.file_uploader(
    "Upload a photo of a waste item",
    type=["jpg", "jpeg", "png", "webp"]
)

if file is not None:
    img = Image.open(file).convert("RGB")

    st.image(img, use_container_width=True)

    # Resize image for model input
    # The model handles pixel scaling internally.
    x = np.asarray(
        img.resize((SIZE, SIZE)),
        dtype="float32"
    )[None, ...]

    probs = model.predict(x, verbose=0)[0]

    top = int(np.argmax(probs))

    # Get display name
    predicted_name = DISPLAY_NAMES.get(
        CLASS_NAMES[top],
        CLASS_NAMES[top]
    )

    if probs[top] < THRESHOLD:
        st.warning(
            f"Not sure (top guess: {predicted_name}, "
            f"{probs[top]:.0%}). Try a clearer photo."
        )
    else:
        st.success(
            f"{predicted_name} ({probs[top]:.0%})"
        )

    st.subheader("Top 5 classes")

    for i in np.argsort(probs)[::-1][:5]:
        display_name = DISPLAY_NAMES.get(
            CLASS_NAMES[i],
            CLASS_NAMES[i]
        )

        st.write(f"{display_name}: {probs[i]:.1%}")
        st.progress(float(probs[i]))
