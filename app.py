import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import gdown
import os

st.title("🕵️ AI Deepfake / Fake Image Detector")
st.write("Upload an image to check if it's Real or AI-generated (Fake)")

MODEL_PATH = "deepfake_cnn_model.h5"
FILE_ID = "1pCHnu8Rh5Vla7GV9qS-8F_ip5JwFF3mK"

@st.cache_resource
def load_my_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model... (first time only, may take a minute)"):
            url = f"https://drive.google.com/uc?id={FILE_ID}"
            gdown.download(url, MODEL_PATH, quiet=False)
    return load_model(MODEL_PATH)

model = load_my_model()

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_column_width=True)

    img_resized = img.resize((128, 128))
    img_array = image.img_to_array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]
    label = "Fake (AI-generated)" if prediction > 0.5 else "Real"
    confidence = prediction if label.startswith("Fake") else 1 - prediction

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence*100:.2f}%")
