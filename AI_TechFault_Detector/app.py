# app.py
import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

st.title("AI Technical Fault Detector")

uploaded_file = st.file_uploader("Upload an image", type=["jpg","png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file).resize((128,128))
    st.image(img, caption='Uploaded Image', use_column_width=True)
    x = np.expand_dims(np.array(img)/255.0, axis=0)
    
    model_path = r"C:\AI_TechFault_Detector\model\technical_fault_detector.h5"
    model = load_model(model_path)
    
    prediction = model.predict(x)
    classes = ['Mechanical Fault','Electrical Fault','Pipeline Leak','No Issue']
    st.write("Prediction:", classes[np.argmax(prediction)])
    st.write("Confidence:", np.max(prediction)*100, "%")
