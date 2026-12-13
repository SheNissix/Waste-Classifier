
import json
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path


# FILE PATHS
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
CONFIG_PATH = BASE_DIR / "model_config.json"


# PAGE CONFIGURATION
st.set_page_config(
    page_title="CityClean Vision - YOLOv8n",
    page_icon="♻️"
)


# LOAD MODEL AND CONFIGURATION
@st.cache_resource
def load_model_and_config():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")

    model = YOLO(str(MODEL_PATH))

    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)

    return model, cfg


model, cfg = load_model_and_config()


# MODEL SETTINGS
SIZE = cfg.get("input_size", 640)
THRESHOLD = cfg.get("confidence_threshold", 0.25)
IOU = cfg.get("iou_threshold", 0.7)


# APPLICATION INTERFACE
st.title("♻️ CityClean Vision: Waste Detection")

st.write(
    "YOLOv8n object detection model trained on a "
    "waste dataset containing 16 waste categories."
)

st.write(
    "Upload an image to identify waste objects "
    "using bounding boxes and confidence scores."
)


# IMAGE UPLOAD
file = st.file_uploader(
    "Upload a photo of waste",
    type=["jpg", "jpeg", "png", "webp"]
)


if file is not None:

    img = Image.open(file).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        img,
        use_container_width=True
    )


    # OBJECT DETECTION
    results = model.predict(
        source=img,
        imgsz=SIZE,
        conf=THRESHOLD,
        iou=IOU,
        verbose=False
    )

    result = results[0]


    # DISPLAY DETECTED IMAGE
    st.subheader("Detection Results")

    annotated_image = result.plot()[:, :, ::-1]

    st.image(
        annotated_image,
        caption="YOLOv8n Detection Output",
        use_container_width=True
    )


    # DISPLAY DETECTION DETAILS
    if result.boxes is not None and len(result.boxes) > 0:

        st.success(
            f"Detected {len(result.boxes)} object(s)."
        )

        st.subheader("Detected Waste Categories")

        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = model.names[class_id]

            st.write(
                f"**{class_name}** — {confidence:.1%} confidence"
            )

    else:

        st.warning("No waste objects detected.")
