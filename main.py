
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model using Joblib
MODEL_PATH = r"C:\Users\csejn\OneDrive\Desktop\fastapi\iris_pipeline.pkl"

model = joblib.load(MODEL_PATH)

print("Iris model loaded successfully!")

# Static files
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR, "static")),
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
        os.path.join(BASE_DIR, "templates", "index.html")
    )


@app.post("/predict")
def predict(data: IrisInput):

    features = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])

    prediction = model.predict(features)[0]

    return {
        "prediction": str(prediction),
        "message": "Prediction completed successfully!"
    }
