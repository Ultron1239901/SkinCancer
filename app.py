from __future__ import annotations

import io
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image

from src.preprocess import prepare_batch
from src.model import load_model, predict, CLASSES
from src.disease_info import get_disease_info

import os
import csv
from datetime import datetime

st.set_page_config(page_title="Skin Disease Detector (Demo)", page_icon="🧪", layout="centered")

# Header
st.title("🧪 Skin Disease Detection (Demo)")
st.caption("Educational app. Not for medical use. Consult a dermatologist for concerns.")

# Sidebar
with st.sidebar:
	st.header("About")
	st.write("This demo classifies skin lesions into 7 categories using HAM10000 dataset.")
	st.markdown("**Classes:** " + ", ".join(CLASSES))
	st.info("🔬 Multi-class classifier trained on HAM10000 with 7 lesion types.")
	log_opt = st.checkbox("Save prediction history (CSV)", value=False)

# Load model once (cached)
@st.cache_resource(show_spinner=True)
def get_model():
	return load_model()

model = get_model()

# Inputs
st.subheader("Input an image")
col1, col2 = st.columns(2)
with col1:
	uploaded = st.file_uploader("Upload a skin image", type=["jpg", "jpeg", "png"]) 
with col2:
	camera_photo = st.camera_input("Or capture from camera")

image: Optional[Image.Image] = None
img_name: Optional[str] = None
if camera_photo is not None:
	image = Image.open(camera_photo)
	img_name = "camera_capture.png"
elif uploaded is not None:
	image = Image.open(uploaded)
	img_name = uploaded.name

if image is not None:
	st.image(image, caption="Input", use_column_width=True)
	with st.spinner("Analyzing..."):
		batch = prepare_batch(image, target_size=(224, 224))
		pred_label, conf, probs = predict(model, batch)
		info = get_disease_info(pred_label)

	st.subheader("Result")
	
	# Add confidence threshold warning
	if conf < 0.7:
		st.warning("⚠️ Low confidence prediction. Consider consulting a dermatologist for uncertain cases.")
	
	st.markdown(f"**Prediction:** {info['name']}")
	st.markdown(f"**Confidence:** {conf * 100:.1f}%")
	st.progress(float(conf))

	st.markdown("---")
	st.markdown("**About the finding**")
	st.write(info["description"])
	st.markdown("**Suggested action**")
	st.write(info["advice"])

	with st.expander("Show class probabilities"):
		for idx, cls in enumerate(CLASSES):
			p = float(probs[idx]) if isinstance(probs, (np.ndarray, list)) and len(probs) == len(CLASSES) else 0.0
			st.write(f"{cls}: {p * 100:.1f}%")

	if log_opt:
		os.makedirs("data", exist_ok=True)
		csv_path = os.path.join("data", "prediction_history.csv")
		file_exists = os.path.isfile(csv_path)
		with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
			writer = csv.writer(f)
			if not file_exists:
				writer.writerow(["timestamp", "image", "prediction", "confidence"])
			writer.writerow([datetime.now().isoformat(timespec="seconds"), img_name or "", pred_label, f"{conf:.4f}"])
		st.success("Prediction saved to history.")
else:
	st.info("Upload an image or use the camera to begin.")

st.markdown("---")
st.caption("This app is not a diagnostic tool. For any medical concerns, seek professional care.")
