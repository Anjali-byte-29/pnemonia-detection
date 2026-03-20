# 🫁 Smart Pneumonia Detection System

An AI-powered chest X-ray analysis system that detects pneumonia using deep learning (MobileNetV2 + Transfer Learning), served via a REST API built with FastAPI.

## 🧠 How It Works
```
Chest X-ray Image
       ↓
  Preprocessing (resize 224×224, normalize)
       ↓
  MobileNetV2 (ImageNet pretrained, fine-tuned on chest X-rays)
       ↓
  Binary Classification: NORMAL vs PNEUMONIA
       ↓
  FastAPI response with confidence score
```

## 📁 Project Structure
```
pneumonia-detection/
├── api/
│   └── main.py            # FastAPI app
├── model/
│   └── train.py           # CNN training script
├── utils/
│   └── gradcam.py         # Grad-CAM explainability
├── tests/
│   └── test_api.py        # API test suite
└── requirements.txt
```

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/Anjali-byte-29/pnemonia-detection.git
cd pnemonia-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the API
```bash
uvicorn api.main:app --reload
```

### 4. Visit the docs
```
http://localhost:8000/docs
```

## 📊 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Check if API is running |
| `/health` | GET | Check if model is loaded |
| `/predict` | POST | Upload X-ray and get prediction |

## 📊 Sample API Response
```json
{
  "prediction": "PNEUMONIA",
  "confidence": 0.94,
  "pneumonia_probability": 0.94,
  "normal_probability": 0.06,
  "message": "Pneumonia detected. Please consult a medical professional."
}
```

## 🔬 Model Details

| Component | Detail |
|---|---|
| Base model | MobileNetV2 (ImageNet weights) |
| Input size | 224 × 224 × 3 |
| Output | Sigmoid (NORMAL vs PNEUMONIA) |
| Loss | Binary cross-entropy |
| Key metric | AUC |

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- FastAPI
- MobileNetV2
- Grad-CAM

## ⚠️ Disclaimer

This tool is for educational purposes only and should not replace professional medical diagnosis.
