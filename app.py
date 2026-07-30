import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

st.title("🕵️ AI Deepfake / Fake Image Detector")
st.write("Upload an image to check if it's Real or AI-generated (Fake)")

model = load_model('deepfake_cnn_model.h5')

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
