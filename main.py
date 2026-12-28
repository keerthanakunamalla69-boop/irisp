
import os
import joblib
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Iris Flower Prediction")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load your actual model filename
MODEL_PATH = os.path.join(BASE_DIR, "iris_pipeline.pkl")

model = joblib.load(MODEL_PATH)

print("Iris model loaded successfully!")

# Your actual folder name is template (singular)
TEMPLATE_DIR = os.path.join(BASE_DIR, "template")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


class IrisInput(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/")
def home():
    return FileResponse(
        os.path.join(TEMPLATE_DIR, "index.html")
    )


@app.post("/predict")
def predict(data: IrisInput):
    try:
        features = np.array([[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])

        prediction = model.predict(features)[0]

        return {
            "success": True,
            "prediction": str(prediction),
            "message": "Prediction successful!"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }
