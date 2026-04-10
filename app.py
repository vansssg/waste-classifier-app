import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("waste_classifier.h5")

# Page config
st.set_page_config(page_title="Waste Classifier", page_icon="♻️")

# Title
st.title("♻️ AI Waste Classifier")
st.write("Take a photo or upload an image of waste")

# Camera input
img_file = st.camera_input("📷 Take a picture")

# File upload option
uploaded_file = st.file_uploader("Or upload an image", type=["jpg", "png"])

# Prediction logic
if img_file is not None or uploaded_file is not None:
    file = img_file if img_file is not None else uploaded_file
    
    img = Image.open(file).resize((128,128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    st.image(img, caption="Your Image")

    if prediction > 0.5:
        st.success("♻️ Recyclable")
    else:
        st.error("🚫 Non-Recyclable")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Deep Learning")