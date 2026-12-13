
for index, box in enumerate(result.boxes):

    # YOLO DETECTION DETAILS
    detection_class = int(box.cls[0])
    detection_name = yolo_model.names[detection_class]
    detection_confidence = float(box.conf[0])

    # GET BOUNDING BOX COORDINATES
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

    # CALCULATE 15% PADDING
    width = x2 - x1
    height = y2 - y1

    pad_x = width * 0.15
    pad_y = height * 0.15

    # EXPAND BOUNDING BOX
    x1 = max(0, int(x1 - pad_x))
    y1 = max(0, int(y1 - pad_y))
    x2 = min(img.width, int(x2 + pad_x))
    y2 = min(img.height, int(y2 + pad_y))

    # CROP DETECTED OBJECT
    cropped_object = img.crop((x1, y1, x2, y2))

    if cropped_object.width == 0 or cropped_object.height == 0:
        continue

    # RESIZE IMAGE
    resized_object = cropped_object.resize(
        (CLASSIFIER_SIZE, CLASSIFIER_SIZE),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        resized_object,
        dtype="float32"
    )

    image_array = np.expand_dims(image_array, axis=0)

    # CLASSIFICATION
    probabilities = classifier.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[predicted_index]
    classification_confidence = float(probabilities[predicted_index])

    # DISPLAY RESULTS
    with st.container(border=True):

        st.write(f"### Object {index + 1}")

        st.image(cropped_object, width=180)

        st.write(f"**YOLOv8n detection:** {detection_name}")
        st.write(f"Detection confidence: {detection_confidence:.1%}")

        if classification_confidence >= CLASSIFIER_THRESHOLD:
            st.success(f"**MobileNetV2:** {predicted_class}")
        else:
            st.warning(
                f"**MobileNetV2:** Not sure "
                f"(top guess: {predicted_class})"
            )

        st.write(
            f"Classification confidence: "
            f"{classification_confidence:.1%}"
        )

        st.caption(
            f"Original crop: {cropped_object.width} × "
            f"{cropped_object.height} pixels"
        )
