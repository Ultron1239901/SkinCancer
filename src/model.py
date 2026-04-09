from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import tensorflow as tf

MODEL_DIR = os.path.join("models", "exported")
MODEL_PATH = os.path.join(MODEL_DIR, "model.h5")
CLASSES_FALLBACK: List[str] = ["acne", "eczema", "psoriasis", "melanoma", "healthy"]


def load_classes() -> List[str]:
	classes_path = os.path.join(MODEL_DIR, "classes.txt")
	if os.path.isfile(classes_path):
		try:
			with open(classes_path, "r", encoding="utf-8") as f:
				lines = [ln.strip() for ln in f.readlines() if ln.strip()]
				if lines:
					return lines
		except Exception:
			pass
	return CLASSES_FALLBACK


CLASSES: List[str] = load_classes()


def _build_demo_model(num_classes: int) -> tf.keras.Model:
	"""Build a tiny CNN so the UI runs even without a trained model file."""
	inputs = tf.keras.Input(shape=(224, 224, 3))
	x = tf.keras.layers.Conv2D(16, 3, activation="relu")(inputs)
	x = tf.keras.layers.MaxPooling2D()(x)
	x = tf.keras.layers.Conv2D(32, 3, activation="relu")(x)
	x = tf.keras.layers.MaxPooling2D()(x)
	x = tf.keras.layers.Conv2D(64, 3, activation="relu")(x)
	x = tf.keras.layers.GlobalAveragePooling2D()(x)
	x = tf.keras.layers.Dense(64, activation="relu")(x)
	outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
	model = tf.keras.Model(inputs, outputs)
	return model


def load_model() -> tf.keras.Model:
	"""Load trained model if available; otherwise return a small demo model."""
	if os.path.isfile(MODEL_PATH):
		try:
			model = tf.keras.models.load_model(MODEL_PATH, compile=False)
			return model
		except Exception:
			pass
	# Fallback demo model
	return _build_demo_model(num_classes=len(CLASSES))


def predict(model: tf.keras.Model, batch_nhwc: np.ndarray) -> Tuple[str, float, np.ndarray]:
	"""Return (predicted_label, confidence, probabilities).

	batch_nhwc: shape (N, 224, 224, 3), values in [0, 1]
	"""
	probs = model.predict(batch_nhwc, verbose=0)
	if probs.ndim == 2:
		probs1 = probs[0]
	else:
		probs1 = probs
	idx = int(np.argmax(probs1))
	conf = float(probs1[idx])
	label = CLASSES[idx]
	return label, conf, probs1
