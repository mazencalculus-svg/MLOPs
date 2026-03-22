from fastapi import FastAPI
import pandas as pd
from mlops_zoomcamp.pipeline import get_pipeline
from mlops_zoomcamp.utils.io import load_config
import mlflow.sklearn
import joblib
from fastapi.responses import JSONResponse
app = FastAPI()

config = load_config()
model_path = config["model"]["path"]
model = joblib.load(model_path)

@app.get("/")
def health_check():
    return {"status": "ok"}

@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])
        prediction = model.predict(df)
        probability = model.predict_proba(df)[:, 1]
        return {
            "prediction": int(prediction[0]),
            "churn_probability": float(probability[0])
        }
    except ValueError as e:
        return JSONResponse(status_code=422, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})