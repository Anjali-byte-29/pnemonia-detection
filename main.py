import io
import os
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel
from typing import Optional
import uvicorn

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Pneumonia Detection API",
    description="Upload a chest X-ray image and get an instant pneumonia prediction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
MODEL_PATH = os.getenv("MODEL_PATH", "model/pneumonia_model.h5")
THRESHOLD  = 0.5

# ── Load model once at startup ────────────────────────────────────────────────
model: Optional[tf.keras.Model] = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print(f"WARNING: Model not found at {MODEL_PATH}. Train the model first.")

# ── Schemas ───────────────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    pneumonia_probability: float
    normal_probability: float
    message: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

# ── Helpers ───────────────────────────────────────────────────────────────────
def preprocess_image(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)
    arr   = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def interpret(prob: float):
    if prob >= THRESHOLD:
        label = "PNEUMONIA"
        msg   = "Pneumonia detected with high confidence. Please consult a medical professional immediately."
    else:
        label = "NORMAL"
        msg   = "No signs of pneumonia detected. Lungs appear normal."
    return label, msg

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Pneumonia Detection API is running. Visit /docs for usage."}

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=model is not None)

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first.",
        )

    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File too large. Max size is 10 MB.")

    try:
        img_array = preprocess_image(image_bytes)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process image.")

    prob_pneumonia = float(model.predict(img_array, verbose=0)[0][0])
    prob_normal    = 1.0 - prob_pneumonia
    label, message = interpret(prob_pneumonia)

    return PredictionResponse(
        prediction=label,
        confidence=max(prob_pneumonia, prob_normal),
        pneumonia_probability=round(prob_pneumonia, 4),
        normal_probability=round(prob_normal, 4),
        message=message,
    )

if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)