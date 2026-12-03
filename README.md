# Pap Smear XAI — Explainable AI Web Application

**B.Tech CSE 5th Semester Mini Project**

A Flask web application that classifies Pap smear cervical cell images using a
trained CNN and generates Grad-CAM heatmaps for visual explainability.

> ⚠️ Educational research prototype only. Not a medical device.

---

## Project Structure

```
pap_smear_xai/
├── app.py                  # Flask entry point
├── requirements.txt
├── README.md
├── models/
│   ├── pap_smear_cnn.keras     ← Place trained model here
│   └── class_names.json
├── uploads/                # Auto-created: uploaded images
├── outputs/                # Auto-created: heatmaps & overlays
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── about.html
│   ├── result.html
│   └── error.html
├── static/
│   ├── css/style.css
│   └── js/script.js
├── utils/
│   ├── file_validation.py
│   ├── preprocessing.py
│   ├── prediction.py
│   └── gradcam.py
└── tests/
    ├── test_routes.py
    └── test_preprocessing.py
```

---

## Setup Instructions

### Step 1 — Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Add the trained model

1. Open `colab_training.ipynb` in Google Colab
2. Connect to a GPU runtime (Runtime → Change runtime type → T4 GPU)
3. Run all cells — the notebook downloads the SIPaKMeD dataset and trains the CNN
4. Download `pap_smear_cnn.keras` from Colab
5. Place it in the `models/` folder

### Step 4 — Run the Flask app

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python Flask |
| Deep Learning | TensorFlow / Keras (MobileNetV2) |
| Explainability | Grad-CAM |
| Image Processing | Pillow, OpenCV |
| Frontend | HTML5, CSS3, JavaScript |
| Training | Google Colab (free GPU) |
| Dataset | SIPaKMeD (Kaggle) |

---

## Cell Classes (SIPaKMeD Dataset)

| Class | Description |
|---|---|
| Dyskeratotic | Abnormal — premature keratinisation |
| Koilocytotic | HPV-associated cytopathic changes |
| Metaplastic | Normal transformation zone cells |
| Parabasal | Immature lower epithelial cells |
| Superficial-Intermediate | Mature normal squamous cells |

---

## Disclaimer

This application is a B.Tech Mini Project research prototype. It is **not a
medical diagnostic device** and must not be used for clinical decisions or
treatment recommendations.
