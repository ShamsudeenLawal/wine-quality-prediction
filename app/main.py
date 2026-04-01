"""FastAPI app for wine classification."""

import os
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# -------------------------------------------------------------------
# Load model safely
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "binary_wine_classifier.joblib",
)

model = joblib.load(MODEL_PATH)

# -------------------------------------------------------------------
# Initialize app
# -------------------------------------------------------------------
app = FastAPI()


# -------------------------------------------------------------------
# Request schema
# -------------------------------------------------------------------
class Wine(BaseModel):
    """Input schema for prediction."""

    wine: List[List[float]]


# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------
@app.get("/", tags=["Health"])
def home() -> dict:
    """Health check endpoint."""
    return {"message": "Your model is live, you can now make predictions."}


@app.post("/predict", tags=["Prediction"])
def predict(item: Wine) -> dict:
    """Generate predictions from input data."""
    batches: List[List[float]] = item.wine

    # Convert to numpy array for model compatibility
    data = np.array(batches, dtype=float)

    predictions = model.predict(data).tolist()

    return {"predictions": predictions}
