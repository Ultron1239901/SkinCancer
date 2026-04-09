# Skin Disease Detection (Mini Project)

Educational demo app that classifies common skin conditions from images using a CNN and displays an explanation, confidence, and suggested actions.

> Disclaimer: This tool is for educational and research purposes only. It is not a medical device and must not be used for diagnosis or treatment. Always consult a qualified clinician.

## Quickstart

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

4. Upload an image or use the camera input. The app will preprocess the image and run inference.

## Model

- By default the app looks for a Keras model at `models/exported/model.h5`.
- If the file is missing, the app falls back to a lightweight demo model so you can run the UI end‑to‑end. For actual results, train/export a model and place it at the path above.

### Expected Classes

```
["acne", "eczema", "psoriasis", "melanoma", "healthy"]
```

If your trained model uses a different class order, update `CLASSES` in `src/model.py` and the mapping in `src/disease_info.py` accordingly.

## Dataset Preparation

Organize your dataset as image folders per class, split into `train/` and `val/` directories. Example layout (class names must match the list above):

```
data/
  images/
    train/
      acne/
      eczema/
      psoriasis/
      melanoma/
      healthy/
    val/
      acne/
      eczema/
      psoriasis/
      melanoma/
      healthy/
```

You can set a custom dataset root via env var `SKIN_DATA_DIR` (default: `data/images`).

## Train a Model

Run transfer learning with MobileNetV2 and export to `models/exported/model.h5`:

```bash
python -m src.train
```

Optional parameters can be changed by editing `src/train.py` (epochs, batch size, classes).

## Download a Dataset from Kaggle (Optional)

1. Create a Kaggle account and generate an API token (`kaggle.json`).
2. Configure Kaggle on your machine:

```bash
mkdir -p ~/.kaggle
copy kaggle.json ~/.kaggle/  # on Windows, place it at %HOMEPATH%\.kaggle\kaggle.json
```

3. Download and prepare a dataset (replace `username/dataset` with the actual Kaggle dataset id that has folders per class):

```bash
python -m src.data_prep username/dataset
```

This will create the expected `data/images/train` and `data/images/val` layout.

## Deploy (Free) — Streamlit Community Cloud

1. Push this folder to a public GitHub repo.
2. Go to `https://streamlit.io/cloud` and sign in.
3. Create a new app and select your repo/branch.
4. Set the entry file to `app.py` and deploy.
5. (Optional) Upload your trained model file at `models/exported/model.h5` to the repo or attach via app secrets/storage.

No extra config is required beyond `requirements.txt` and `app.py`.

## Data Privacy

- Do not upload personal images to external services.
- This demo runs locally in your environment.

## Tech Stack

- Python, Streamlit (UI)
- TensorFlow/Keras (model)
- OpenCV/Pillow/Numpy (preprocessing)

## Notes

- If TensorFlow installation is heavy on your machine, consider using a pre‑exported small model file to avoid building from source.
- The app can optionally save a CSV of predictions at `data/prediction_history.csv` via a sidebar toggle.
