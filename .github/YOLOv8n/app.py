
import json
import numpy as np
import streamlit as st
import tensorflow as tf

from ultralytics import YOLO
from PIL import Image
from pathlib import Path


# FILE PATHS
BASE_DIR = Path(__file__).resolve().parent

YOLO_MODEL_PATH = BASE_DIR / "best.pt"
YOLO_CONFIG_PATH = BASE_DIR / "model_config.json"

CLASSIFIER_DIR = BASE_DIR.parent / "MobileNetV2"
CLASSIFIER_MODEL_PATH = CLASSIFIER_DIR / "mnv2_finetuned.keras"
CLASSIFIER_CONFIG_PATH = CLASSIFIER_DIR / "model_config.json"


# PAGE CONFIGURATION
st.set_page_config(
    page_title="CityClean Vision",
    page_icon="♻️"
)


# LOAD BOTH MODELS
@st.cache_resource
def load_models():

    required_files = [
        YOLO_MODEL_PATH,
        YOLO_CONFIG_PATH,
        CLASSIFIER_MODEL_PATH,
        CLASSIFIER_CONFIG_PATH
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    yolo_model = YOLO(str(YOLO_MODEL_PATH))

    classifier = tf.keras.models.load_model(
        str(CLASSIFIER_MODEL_PATH),
        compile=False
    )

    with open(YOLO_CONFIG_PATH, "r") as f:
        yolo_cfg = json.load(f)

    with open(CLASSIFIER_CONFIG_PATH, "r") as f:
        classifier_cfg = json.load(f)

    return yolo_model, classifier, yolo_cfg, classifier_cfg


yolo_model, classifier, yolo_cfg, classifier_cfg = load_models()


# MODEL SETTINGS
YOLO_SIZE = yolo_cfg.get("input_size", 640)
YOLO_THRESHOLD = yolo_cfg.get("confidence_threshold", 0.25)
YOLO_IOU = yolo_cfg.get("iou_threshold", 0.7)

CLASSIFIER_SIZE = classifier_cfg.get("input_size", 224)
CLASSIFIER_THRESHOLD = classifier_cfg.get("threshold", 0.6)

CLASS_NAMES = classifier_cfg["class_names"]


# APPLICATION INTERFACE
st.title("♻️ CityClean Vision")

st.write(
    "An integrated waste recognition system combining "
    "YOLOv8n object detection and MobileNetV2 image classification."
)

st.info(
    "YOLOv8n locates individual waste objects, while "
    "MobileNetV2 classifies each detected object."
)


# IMAGE UPLOAD
file = st.file_uploader(
    "Upload a photo of waste",
    type=["jpg", "jpeg", "png", "webp"]
)


if file is not None:

    img = Image.open(file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(img, use_container_width=True)


    # STEP 1: OBJECT DETECTION
    results = yolo_model.predict(
        source=img,
        imgsz=YOLO_SIZE,
        conf=YOLO_THRESHOLD,
        iou=YOLO_IOU,
        verbose=False
    )

    result = results[0]


    # DISPLAY DETECTION IMAGE
    st.subheader("YOLOv8n Detection")

    annotated_image = result.plot()[:, :, ::-1]

    st.image(
        annotated_image,
        caption="Detected objects and bounding boxes",
        use_container_width=True
    )


    # STEP 2: CLASSIFY EACH DETECTED OBJECT
    if result.boxes is not None and len(result.boxes) > 0:

        st.success(
            f"YOLOv8n detected {len(result.boxes)} object(s)."
        )

        st.subheader("Combined Classification Results")

        for index, box in enumerate(result.boxes):

            # YOLO DETECTION DETAILS
            detection_class = int(box.cls[0])
            detection_name = yolo_model.names[detection_class]
            detection_confidence = float(box.conf[0])

            # GET BOUNDING BOX COORDINATES
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(img.width, int(x2))
            y2 = min(img.height, int(y2))

            # CROP DETECTED OBJECT
            cropped_object = img.crop((x1, y1, x2, y2))

            if cropped_object.width == 0 or cropped_object.height == 0:
                continue

            # PREPARE IMAGE FOR MOBILENETV2
            resized_object = cropped_object.resize(
                (CLASSIFIER_SIZE, CLASSIFIER_SIZE)
            )

            image_array = np.asarray(
                resized_object,
                dtype="float32"
            )

            image_array = np.expand_dims(image_array, axis=0)

            # STEP 3: CLASSIFICATION
            probabilities = classifier.predict(
                image_array,
                verbose=0
            )[0]

            predicted_index = int(np.argmax(probabilities))
            predicted_class = CLASS_NAMES[predicted_index]
            classification_confidence = float(
                probabilities[predicted_index]
            )

            # DISPLAY RESULTS
            with st.container(border=True):

                st.write(f"### Object {index + 1}")

                st.image(
                    cropped_object,
                    caption="Detected object crop",
                    width=180
                )

                st.write(
                    f"**YOLOv8n detection:** {detection_name}"
                )

                st.write(
                    f"Detection confidence: {detection_confidence:.1%}"
                )

                if classification_confidence >= CLASSIFIER_THRESHOLD:

                    st.success(
                        f"**MobileNetV2 classification:** {predicted_class}"
                    )

                else:

                    st.warning(
                        f"**MobileNetV2 classification:** Not sure "
                        f"(top guess: {predicted_class})"
                    )

                st.write(
                    f"Classification confidence: "
                    f"{classification_confidence:.1%}"
                )

    else:

        st.warning("No waste objects detected by YOLOv8n.")
