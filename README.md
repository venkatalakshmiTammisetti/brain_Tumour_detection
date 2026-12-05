# NeuroScan AI: Brain Tumour Detection

A deep learning web app that classifies brain MRI images as **tumour** or **no tumour** using MobileNetV2 transfer learning, with a Flask interface.

> This is a student project for learning only. It is not a medical diagnosis tool.

## Features
- Upload a brain MRI image (JPG, JPEG or PNG)
- Automatic cropping, resizing (224×224) and normalization
- Prediction with a confidence score
- Model performance dashboard

## Technologies
Python, TensorFlow, Keras, MobileNetV2, OpenCV, NumPy, scikit-learn, Flask, HTML, CSS, JavaScript, Chart.js

## Dataset
[Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) from Kaggle: 253 images (155 tumour, 98 healthy).

## Results

| Metric | Score |
|---|---|
| Accuracy | 94.12% |
| Precision (tumour) | 93.75% |
| Recall (tumour) | 96.77% |
| F1-score (tumour) | 95.24% |

Measured on a 51-image hold-out split. The same split was used for early stopping, so these scores are likely optimistic.

## How It Works
1. Upload an MRI image
2. The image is cropped, resized and normalized
3. The MobileNetV2-based model analyzes it
4. The predicted class and confidence are shown

## Run Locally
```bash
git clone https://github.com/venkatalakshmiTammisetti/brain_Tumour_detection.git
cd brain_Tumour_detection
pip install -r requirements.txt -r requirements-train.txt
```
If the project contains `convert.py`, run `python convert.py`. Then start the app:
```bash
python app.py
```
Open http://localhost:5000

## Screenshots

### Home
![Home](screenshots/home.png)

### About the Project
![About the project](screenshots/aboutproject.png)

### How It Works
![How it works](screenshots/working.png)

### Technologies
![Technologies](screenshots/technologies.png)

### Upload
![Upload page](screenshots/upload.png)

### Uploaded Image
![Uploaded MRI](screenshots/uploaded.png)

### Prediction
![Prediction result](screenshots/prediction.png)

### Confusion Matrix
![Confusion matrix](screenshots/confusionmatrix.png)

### Classification Report
![Classification report](screenshots/report.png)

### Training Accuracy
![Training accuracy](screenshots/trianingaccuracy.png)

### Training Loss
![Training loss](screenshots/trainingloss.png)

## Author
[Venkata Lakshmi Tammisetti](https://github.com/venkatalakshmiTammisetti)