from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple, List

import tensorflow as tf
from tensorflow.keras import layers as L

DATA_DIR = os.environ.get("SKIN_DATA_DIR", os.path.join("data", "images"))
EXPORT_DIR = os.path.join("models", "exported")
EXPORT_PATH = os.path.join(EXPORT_DIR, "model.h5")
CLASSES_TXT = os.path.join(EXPORT_DIR, "classes.txt")
IMG_SIZE: Tuple[int, int] = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

DEFAULT_CLASSES = ["acne", "eczema", "psoriasis", "melanoma", "healthy"]


def get_classes() -> List[str]:
	# Allow override via env or preexisting classes.txt
	env_classes = os.environ.get("SKIN_CLASSES")
	if env_classes:
		return [c.strip() for c in env_classes.split(",") if c.strip()]
	if os.path.isfile(CLASSES_TXT):
		with open(CLASSES_TXT, "r", encoding="utf-8") as f:
			lines = [ln.strip() for ln in f.readlines() if ln.strip()]
			if lines:
				return lines
	return DEFAULT_CLASSES


def build_datasets(data_dir: str, class_names: List[str]):
	train_dir = os.path.join(data_dir, "train")
	val_dir = os.path.join(data_dir, "val")
	train_ds = tf.keras.utils.image_dataset_from_directory(
		train_dir,
		labels="inferred",
		label_mode="categorical",
		class_names=class_names,
		image_size=IMG_SIZE,
		batch_size=BATCH_SIZE,
		seed=SEED,
	)
	val_ds = tf.keras.utils.image_dataset_from_directory(
		val_dir,
		labels="inferred",
		label_mode="categorical",
		class_names=class_names,
		image_size=IMG_SIZE,
		batch_size=BATCH_SIZE,
		seed=SEED,
	)
	# Basic performance tweaks
	train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
	val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
	return train_ds, val_ds


def build_model(num_classes: int) -> tf.keras.Model:
	base = tf.keras.applications.MobileNetV2(
		input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
		include_top=False,
		weights="imagenet",
	)
	base.trainable = False
	inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
	x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
	x = base(x, training=False)
	x = L.GlobalAveragePooling2D()(x)
	x = L.Dropout(0.2)(x)
	outputs = L.Dense(num_classes, activation="softmax")(x)
	model = tf.keras.Model(inputs, outputs)
	model.compile(
		optimizer=tf.keras.optimizers.Adam(1e-3),
		loss="categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model


def main() -> None:
	os.makedirs(EXPORT_DIR, exist_ok=True)
	class_names = get_classes()
	train_ds, val_ds = build_datasets(DATA_DIR, class_names)
	model = build_model(num_classes=len(class_names))
	callbacks = [
		tf.keras.callbacks.ModelCheckpoint(EXPORT_PATH, save_best_only=True, monitor="val_accuracy", mode="max"),
		tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy", mode="max"),
	]
	model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
	# Ensure export exists even if checkpoint not triggered
	if not os.path.exists(EXPORT_PATH):
		model.save(EXPORT_PATH)
	with open(CLASSES_TXT, "w", encoding="utf-8") as f:
		f.write("\n".join(class_names))
	print(f"Model exported to {EXPORT_PATH}")
	print(f"Classes saved to {CLASSES_TXT}: {class_names}")


if __name__ == "__main__":
	main()
