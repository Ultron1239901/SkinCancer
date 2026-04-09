from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def ensure_rgb(image: Image.Image) -> Image.Image:
	if image.mode != "RGB":
		return image.convert("RGB")
	return image


def apply_clahe_rgb(image_rgb: np.ndarray) -> np.ndarray:
	"""Apply CLAHE on the L channel in LAB space for gentle local contrast."""
	lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
	l, a, b = cv2.split(lab)
	clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
	l2 = clahe.apply(l)
	lab2 = cv2.merge([l2, a, b])
	return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)


def preprocess_image(image: Image.Image, target_size: tuple[int, int] = (224, 224), use_clahe: bool = True) -> np.ndarray:
	"""Convert PIL image to float32 normalized array [0,1], optionally enhanced, resized.

	Returns HWC array shaped (H, W, 3), dtype float32.
	"""
	img = ensure_rgb(image)
	arr = np.array(img)
	if use_clahe:
		try:
			arr = apply_clahe_rgb(arr)
		except Exception:
			# If OpenCV fails for any reason, continue without CLAHE
			pass
	resized = cv2.resize(arr, target_size, interpolation=cv2.INTER_AREA)
	normalized = resized.astype(np.float32) / 255.0
	return normalized


def prepare_batch(image: Image.Image, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
	"""Return NCHW or NHWC batch depending on model; here we use NHWC with N=1."""
	pre = preprocess_image(image, target_size=target_size)
	batch = np.expand_dims(pre, axis=0)
	return batch
