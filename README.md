# Brain Tumor Detection

Classifies brain MRI images as tumor or healthy using MobileNetV2 transfer learning, with a Flask web interface.

## Results
See the Model Performance page, generated from `model/metrics.json`. The 51-image hold-out split is also used for early stopping, so treat results as optimistic.

## Run locally
1. `pip install -r requirements.txt`
2. Make sure `model/` holds `brain_tumor_model.keras` and `metrics.json`
3. `python app.py`, then open http://localhost:5000

## Retrain
1. Download the Kaggle dataset `navoneel/brain-mri-images-for-brain-tumor-detection`
2. Place its `yes` and `no` folders in `dataset/`
3. `pip install -r requirements.txt -r requirements-train.txt` and `python train.py`

## Disclaimer
For learning only. Not for medical diagnosis.
