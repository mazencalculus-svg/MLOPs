# Customer Churn Prediction (MLOps practice project)

A small end-to-end ML service that predicts whether a bank customer will churn.
It covers training with experiment tracking, a REST API, a web UI, tests, a Docker image, and a CI/CD pipeline.

> **Honest note:** I built this while following the DataTalksClub MLOps Zoomcamp, with AI assistance
> for much of the code. I'm now reading through it and refactoring parts to understand it properly.
> <!-- TODO: edit this line so it matches what is true for you -->

## What it does

- Trains a bagged decision-tree ensemble (`BaggingClassifier` with `DecisionTreeClassifier(max_depth=8)`, 190 estimators) on bank customer data.
- Logs parameters and ROC-AUC to **MLflow** so runs can be compared.
- Serves predictions through a **FastAPI** backend (`POST /predict`, `GET /` health check).
- Provides a **Streamlit** frontend that calls the API.
- Runs tests with **pytest** and builds/deploys through **GitHub Actions** (deployed to Railway; not currently live).

## Results

| Metric | Value |
|---|---|
| ROC-AUC (20% hold-out split, `random_state=42`) | ~0.889 |
| Dataset size | 165,034 rows |
| Churn rate | ~21% |

## Project structure

```
app.py                      FastAPI service
streamlit_app.py            Streamlit UI (calls the API)
config/main.yaml            data paths, features, model parameters
src/mlops_zoomcamp/
    prep.py                 preprocessing
    pipeline.py             preprocessing + model pipeline
    train.py                training, evaluation, MLflow logging
    utils/io.py             config loading
tests/                      pytest tests (API, pipeline, data)
Dockerfile                  multi-stage build, runs API (8000) and UI (8501)
.github/workflows/ci.yml    CI/CD
```

## Run it

**With Docker**

```bash
docker build -t churn-app .
docker run -p 8000:8000 -p 8501:8501 churn-app
```

- API: http://localhost:8000 (docs at `/docs`)
- UI: http://localhost:8501

**Train locally**

```bash
poetry install
# start an MLflow server (default tracking URI is http://127.0.0.1:5001, override with MLFLOW_TRACKING_URI)
poetry run python -m mlops_zoomcamp.train
```

**Run the tests**

```bash
poetry run pytest tests/ -v
```
<!-- TODO: run these commands yourself once and fix anything that doesn't work as written -->

## Data

Kaggle bank churn dataset (Playground Series, S4E1). The CSV is not included in this repo; download it and place it at `data/train.csv`.
<!-- TODO: add the exact Kaggle link and check the license -->

## Known limitations / what I'd improve

- `/predict` accepts a raw dict; a Pydantic request model would give proper input validation.
- The Streamlit app doesn't handle API errors gracefully.
- Only ROC-AUC is tracked; adding precision/recall and F1 would give a fuller picture.
- No live deployment at the moment.

## Tech

Python, FastAPI, Streamlit, scikit-learn, MLflow, Docker, Poetry, pytest, GitHub Actions
