from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import os
from typing import List
import numpy as np

app = FastAPI(
    title="ML Model Serving API",
    description="REST API for serving scikit-learn classification models",
    version="1.0.0"
)

# Global variable to store the loaded model
model = None
model_path = os.getenv("MODEL_PATH", "model.pkl")


class PredictionRequest(BaseModel):
    features: List[float]


class PredictionResponse(BaseModel):
    prediction: int
    probabilities: List[float] = None


@app.on_event("startup")
async def load_model():
    """Load the pickled model on startup"""
    global model
    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        
        print(f"Model loaded successfully from {model_path}")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "ML Model Serving API",
        "status": "running",
        "model_loaded": model is not None
    }


@app.get("/health")
async def health_check():
    """Health check endpoint for Docker"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict endpoint that accepts a feature vector and returns predictions
    
    Args:
        request: PredictionRequest containing a list of features
        
    Returns:
        PredictionResponse with prediction class and probabilities (if available)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert features to numpy array and reshape for sklearn
        features_array = np.array(request.features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        
        # Get probabilities if available (for classifiers with predict_proba)
        probabilities = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features_array)[0].tolist()
        
        return PredictionResponse(
            prediction=int(prediction),
            probabilities=probabilities
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")


@app.get("/model/info")
async def model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_type": type(model).__name__,
        "model_path": model_path,
    }
    
    # Add feature count if available
    if hasattr(model, "n_features_in_"):
        info["n_features"] = model.n_features_in_
    elif hasattr(model, "n_features_"):
        info["n_features"] = model.n_features_
    
    return info

