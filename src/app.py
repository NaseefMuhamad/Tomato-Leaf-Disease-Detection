import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------- APP TITLE ----------------
st.set_page_config(page_title="Crop Disease Detector", layout="centered")
st.title("🌱 Crop Disease Detector")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/crop_model.keras")

try:
    model = load_model()
except Exception as e:
    model = None
    st.warning("⚠️ Trained model not found. Please train and save `models/crop_model.keras`.")

# ---------------- CLASS NAMES ----------------
class_names = [
    "Tomato - Healthy",
    "Tomato - Early Blight",
    "Tomato - Late Blight",
    "Tomato - Yellow Leaf Curl Virus"
]

# ---------------- SIDEBAR ----------------
st.sidebar.header("Instructions")
st.sidebar.info("Upload a tomato leaf image to detect disease.\n\n"
                "The model will classify into one of four categories and show confidence scores.")

# ---------------- FILE UPLOADER ----------------
file = st.file_uploader("📤 Upload a leaf image", type=["jpg", "jpeg", "png"])

if file:
    # Preprocess image
    
    img = Image.open(file).convert("RGB")   # force RGB
    img = img.resize((224, 224))            # same size as training
    x = np.array(img, dtype="float32")      # ensure float32
    x = x / 255.0                           # same normalization
    x = np.expand_dims(x, axis=0) 

    # ---------------- PREDICTION ----------------
    if model is not None:
        preds = model.predict(x)
        idx = int(np.argmax(preds))
        confidence = preds[0][idx] * 100

        st.success(f"🌿 Prediction: **{class_names[idx]}** "
                   f"(confidence {confidence:.2f}%)")

        # Show all class probabilities as a bar chart
        prob_dict = {class_names[i]: float(preds[0][i]) for i in range(len(class_names))}
        st.subheader("Class Probabilities")
        st.bar_chart(prob_dict)

    else:
        st.warning("⚠️ Trained model not found — please run training first or provide `models/crop_model.keras`.")