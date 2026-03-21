import logging
import os
from typing import Any
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from mlops_zoomcamp.pipeline import get_pipeline
from mlops_zoomcamp.utils.io import load_config

logger = logging.getLogger(__name__)


def load_data(path: str, drop_columns: list, target: str):

    data = pd.read_csv(path)
    x = data.drop(columns=drop_columns + [target])
    y = data[target]
    return x, y


def evaluate(model, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    
    y_pred = model.predict_proba(x_test)[:, 1]
    return {
        "roc_auc": roc_auc_score(y_test, y_pred)
    }


def run_training(config: dict) -> Any:
    model_path = config["model"]["path"]
    x, y = load_data(
        path=config["data"]["training_path"],
        drop_columns=config["features"]["drop_columns"],
        target=config["features"]["target"],
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42  
    )

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("churn_model_training")
    with mlflow.start_run():
      
        mlflow.log_params(config["model"]["params"])

    
        model = get_pipeline(
            cat_col=config["features"]["categorical"],
            num_col=config["features"]["numerical"],
        )
        model.fit(x_train, y_train)
        logger.info("Model training complete.")

        metrics = evaluate(model, x_test, y_test)
        mlflow.log_metrics(metrics)
        logger.info("Metrics: %s", metrics)
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model,model_path)
        mlflow.sklearn.log_model(model, "model")

    return model


def main():
    logging.basicConfig(level=logging.INFO)
    config = load_config()
    model = run_training(config)
    logger.info("Training complete: %s", model)


if __name__ == "__main__":
    main()