from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm

# Expected classes for this project
CLASSES = ["acne", "eczema", "psoriasis", "melanoma", "healthy"]


def ensure_dirs(path: str) -> None:
	Path(path).mkdir(parents=True, exist_ok=True)


def unzip(zip_path: str, to_dir: str) -> None:
	with zipfile.ZipFile(zip_path, 'r') as zf:
		zf.extractall(to_dir)


def copy_with_progress(src_files: List[Path], dst_dir: Path) -> None:
	dst_dir.mkdir(parents=True, exist_ok=True)
	for p in tqdm(src_files, desc=f"Copying -> {dst_dir}"):
		shutil.copy2(str(p), str(dst_dir / p.name))


def prepare_from_flat_folder(source_dir: str, out_root: str, val_fraction: float = 0.2) -> None:
	"""
	Prepare dataset from a flat folder structure:
	- source_dir/class_name/*.jpg
	Creates out_root/train/<class>/ and out_root/val/<class>/ with split.
	"""
	source = Path(source_dir)
	train_root = Path(out_root) / "train"
	val_root = Path(out_root) / "val"
	for cls in CLASSES:
		cls_dir = source / cls
		if not cls_dir.exists():
			print(f"Warning: missing class folder: {cls_dir}")
			continue
		files = sorted([p for p in cls_dir.iterdir() if p.is_file()])
		if not files:
			print(f"Warning: no files in {cls_dir}")
			split_idx = max(1, int((1.0 - val_fraction) * len(files))) if files else 0
		train_files = files[:split_idx]
		val_files = files[split_idx:]
		copy_with_progress(train_files, train_root / cls)
		copy_with_progress(val_files, val_root / cls)


def kaggle_download(dataset: str, target_zip: str) -> None:
	"""Download a Kaggle dataset zip using the kaggle CLI API name (e.g., 'username/dataset')."""
	# We rely on kaggle CLI being configured with API token
	os.system(f"kaggle datasets download -d {dataset} -p {os.path.dirname(target_zip)} -o")


def extract_first_zip_in(dir_path: str) -> str:
	"""Return path to first .zip in directory and extract it; return extracted dir path."""
	d = Path(dir_path)
	zips = list(d.glob("*.zip"))
	if not zips:
		raise FileNotFoundError(f"No zip files found in {dir_path}")
	zip_path = zips[0]
	with zipfile.ZipFile(zip_path, 'r') as zf:
		members = zf.namelist()
		root_member = members[0].split('/')[0]
		zf.extractall(dir_path)
	return str(d / root_member)


def main_kaggle(dataset: str, out_root: str = os.path.join("data", "images")) -> None:
	"""Download a Kaggle dataset and arrange into train/val layout expected by training script."""
	tmp_dir = os.path.join("data", "_tmp_kaggle")
	ensure_dirs(tmp_dir)
	print(f"Downloading {dataset} to {tmp_dir} ...")
	kaggle_download(dataset, os.path.join(tmp_dir, "dataset.zip"))
	print("Extracting ...")
	extracted = extract_first_zip_in(tmp_dir)
	print(f"Preparing train/val in {out_root} ...")
	prepare_from_flat_folder(extracted, out_root)
	print("Done.")


def prepare_ham10000(ham_root: str, out_root: str = os.path.join("data", "images"), val_fraction: float = 0.2) -> None:
	"""Prepare HAM10000 with all 7 original classes.

	ham_root should point to the extracted folder containing images (.jpg) and metadata CSVs.
	This function maps HAM10000 classes to readable names:
	- 'mel' -> 'melanoma'
	- 'bcc' -> 'basal_cell_carcinoma' 
	- 'bkl' -> 'benign_keratosis'
	- 'df' -> 'dermatofibroma'
	- 'nv' -> 'melanocytic_nevus'
	- 'vasc' -> 'vascular_lesion'
	- 'akiec' -> 'actinic_keratosis'
	"""
	from csv import DictReader

	ham_path = Path(ham_root)
	# Typical files: HAM10000_images_part_1, HAM10000_images_part_2, HAM10000_metadata.csv
	meta_csv = None
	for cand in ["HAM10000_metadata.csv", "hmnist_64_64_L.csv"]:
		if (ham_path / cand).exists():
			meta_csv = ham_path / cand
			break
	if meta_csv is None:
		raise FileNotFoundError("Could not find HAM10000 metadata CSV in provided folder.")

	images_dir1 = ham_path / "HAM10000_images_part_1"
	images_dir2 = ham_path / "HAM10000_images_part_2"
	img_dirs = [p for p in [images_dir1, images_dir2] if p.exists()]
	if not img_dirs:
		raise FileNotFoundError("Could not find HAM10000 image folders.")

	# HAM10000 class mapping
	class_mapping = {
		'mel': 'melanoma',
		'bcc': 'basal_cell_carcinoma',
		'bkl': 'benign_keratosis', 
		'df': 'dermatofibroma',
		'nv': 'melanocytic_nevus',
		'vasc': 'vascular_lesion',
		'akiec': 'actinic_keratosis'
	}

	# Read metadata
	id_to_label: Dict[str, str] = {}
	with open(meta_csv, "r", encoding="utf-8") as f:
		reader = DictReader(f)
		for row in reader:
			image_id = row.get("image_id")
			dx = row.get("dx")
			if not image_id or not dx:
				continue
			mapped = class_mapping.get(dx.strip().lower())
			if mapped:
				id_to_label[image_id.strip()] = mapped

	# Gather image paths
	all_images: List[Path] = []
	for d in img_dirs:
		all_images.extend(sorted(d.glob("*.jpg")))

	# Group by class
	class_files: Dict[str, List[Path]] = {cls: [] for cls in class_mapping.values()}
	print(f"Total images found: {len(all_images)}")
	print(f"Total labels in metadata: {len(id_to_label)}")
	
	for p in all_images:
		stem = p.stem
		label = id_to_label.get(stem)
		if label and label in class_files:
			class_files[label].append(p)
	
	print("Files per class:")
	for cls, files in class_files.items():
		print(f"  {cls}: {len(files)} files")

	# Split each class
	train_root = Path(out_root) / "train"
	val_root = Path(out_root) / "val"
	
	for class_name, files in class_files.items():
		if not files:
			print(f"Warning: no files for class {class_name}")
			continue
			
		def split(files: List[Path]) -> Tuple[List[Path], List[Path]]:
			idx = max(1, int((1 - val_fraction) * len(files)))
			return files[:idx], files[idx:]

		train_files, val_files = split(files)
		copy_with_progress(train_files, train_root / class_name)
		copy_with_progress(val_files, val_root / class_name)
		print(f"Class {class_name}: {len(files)} total, {len(train_files)} train, {len(val_files)} val")
	
	print("HAM10000 prepared into:", out_root)


if __name__ == "__main__":
	# Usage:
	# python -m src.data_prep username/dataset             # Kaggle generic
	# python -m src.data_prep ham <path_to_ham_extracted>  # HAM10000 binary prep
	import sys
	if len(sys.argv) >= 2 and sys.argv[1] == "ham":
		ham_root = sys.argv[2] if len(sys.argv) >= 3 else "skin-cancer-mnist-ham10000"
		prepare_ham10000(ham_root)
	else:
		ds = sys.argv[1] if len(sys.argv) > 1 else ""
		if not ds:
			raise SystemExit("Usage: python -m src.data_prep <kaggle_dataset_id> | ham <ham_root>")
		main_kaggle(ds)
