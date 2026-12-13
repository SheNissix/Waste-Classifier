
# GET BOUNDING BOX COORDINATES
x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

# CALCULATE PADDING (15%)
width = x2 - x1
height = y2 - y1

pad_x = width * 0.15
pad_y = height * 0.15

# EXPAND BOUNDING BOX
x1 = max(0, int(x1 - pad_x))
y1 = max(0, int(y1 - pad_y))
x2 = min(img.width, int(x2 + pad_x))
y2 = min(img.height, int(y2 + pad_y))

# CROP FROM ORIGINAL IMAGE
cropped_object = img.crop((x1, y1, x2, y2))

if cropped_object.width == 0 or cropped_object.height == 0:
    continue

# RESIZE USING HIGH-QUALITY INTERPOLATION
resized_object = cropped_object.resize(
    (CLASSIFIER_SIZE, CLASSIFIER_SIZE),
    Image.Resampling.LANCZOS
)

image_array = np.asarray(
    resized_object,
    dtype="float32"
)

image_array = np.expand_dims(image_array, axis=0)
