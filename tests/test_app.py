import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np


from app import app

client = TestClient(app)



def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_correct_keys(mock_model):
    # patch joblib.load so no real model.pkl needed
    with patch("app.model", mock_model):
        response = client.post("/predict", json={
            "CreditScore": 600,
            "Geography": "France",
            "Gender": "Male",
            "Age": 30,
            "Tenure": 3,
            "Balance": 1000.0,
            "NumOfProducts": 1,
            "HasCrCard": 1,
            "IsActiveMember": 1,
            "EstimatedSalary": 50000.0
        })
    assert response.status_code == 200
    assert "prediction" in response.json()
    assert "churn_probability" in response.json()


def test_predict_probability_between_0_and_1(mock_model):
    with patch("app.model", mock_model):
        response = client.post("/predict", json={
            "CreditScore": 600,
            "Geography": "France",
            "Gender": "Male",
            "Age": 30,
            "Tenure": 3,
            "Balance": 1000.0,
            "NumOfProducts": 1,
            "HasCrCard": 1,
            "IsActiveMember": 1,
            "EstimatedSalary": 50000.0
        })
    prob = response.json()["churn_probability"]
    assert 0.0 <= prob <= 1.0


def test_predict_invalid_input():
    response = client.post("/predict", json={"bad_field": 99})
    assert response.status_code == 422
    assert "error" in response.json()