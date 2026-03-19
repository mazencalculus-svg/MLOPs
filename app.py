from fastapi import FastAPI
import pandas as pd
from mlops_zoomcamp.pipeline import get_pipeline
from mlops_zoomcamp.utils.io import load_config
import mlflow.sklearn

app = FastAPI()

config = load_config()
model = mlflow.sklearn.load_model("mlartifacts/0/models/m-cd0ff9f273e642f0afaefc534cf37c8e/artifacts")

@app.get("/")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    probability = model.predict_proba(df)[:, 1]
    return {
        "prediction": int(prediction[0]),
        "churn_probability": float(probability[0])
    }