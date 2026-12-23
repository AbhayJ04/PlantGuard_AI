"""Streamlit interface for PlantGuard AI."""
from pathlib import Path
import json
import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "plantguard_model.keras"
LABELS_PATH = ARTIFACTS / "class_names.json"
IMAGE_SIZE = 224

st.set_page_config(
    page_title="PlantGuard AI",
    page_icon="🌿",
    layout="wide"
)

@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Train the model first; see README.md."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels

def prepare_image(pil_image):
    """Convert uploaded RGB image to resized RGB float32 batch."""
    rgb = np.array(pil_image.convert("RGB"))
    # OpenCV is used for consistent resizing; model includes MobileNet preprocessing.
    resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return np.expand_dims(resized.astype(np.float32), axis=0)

def split_label(label):
    # PlantVillage labels conventionally look like Crop___Disease_name.
    if "___" in label:
        crop, disease = label.split("___", 1)
    else:
        crop, disease = "Unknown crop", label
    disease = disease.replace("_", " ")
    if disease.lower() == "healthy":
        status = "Healthy"
    else:
        status = "Possible disease"
    return crop.replace("_", " "), disease, status

st.title("🌿 PlantGuard AI")
st.caption("Computer-vision screening of plant leaf diseases across multiple crops")
st.markdown(
    "Upload a clear leaf photograph. The model returns its most likely class "
    "and the top alternative predictions."
)

try:
    model, class_names = load_assets()
except Exception as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("About this model")
    st.write("Architecture: MobileNetV2 transfer learning")
    st.write(f"Supported classes: {len(class_names)}")
    st.write("Input size: 224 × 224 RGB")
    st.warning(
        "This is a screening aid, not a laboratory diagnosis. "
        "Predictions can fail on field images, unfamiliar crops, poor lighting "
        "or symptoms absent from the training data."
    )

uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"])

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Uploaded leaf image", use_container_width=True)
        with right:
            st.subheader("Image details")
            st.write(f"Dimensions: {image.width} × {image.height}")
            st.write("Format: RGB")

        if st.button("Analyze leaf", type="primary", use_container_width=True):
            with st.spinner("Analyzing image..."):
                batch = prepare_image(image)
                probabilities = model.predict(batch, verbose=0)[0]

            order = np.argsort(probabilities)[::-1]
            best_idx = int(order[0])
            best_label = class_names[best_idx]
            confidence = float(probabilities[best_idx])
            crop, disease, status = split_label(best_label)

            st.divider()
            st.subheader("Prediction")
            a, b, c = st.columns(3)
            a.metric("Predicted crop", crop)
            b.metric("Predicted condition", disease)
            c.metric("Model score", f"{confidence * 100:.1f}%")

            if confidence >= 0.70:
                st.success(f"{status}: {crop} — {disease}")
            elif confidence >= 0.45:
                st.warning(
                    "Uncertain prediction. The leading class is shown, "
                    "but the model score is not strong."
                )
            else:
                st.error(
                    "Very uncertain prediction. Do not rely on this result; "
                    "try a clearer image or expert assessment."
                )

            st.subheader("Top 5 predictions")
            for idx in order[:5]:
                label_crop, label_disease, _ = split_label(class_names[int(idx)])
                score = float(probabilities[int(idx)])
                st.write(f"**{label_crop} — {label_disease}** · {score*100:.2f}%")
                st.progress(score)

            st.info(
                "A softmax score is not a calibrated probability and does not "
                "prove that the plant has the predicted disease. The model can "
                "be confidently wrong on images outside its training distribution."
            )
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
else:
    st.info("Upload a leaf image to begin.")
