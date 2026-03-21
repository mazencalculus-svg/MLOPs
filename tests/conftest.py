import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
import numpy as np
@pytest.fixture
def mock_csv(tmp_path):
    file_path = tmp_path / "mini_train.csv"
    data = {
    'id': range(10),
    'CustomerId': range(10, 20),
    'Surname': ['Smith'] * 10,
    'CreditScore': [600] * 10,      
    'Geography': ['France'] * 10,
    'Gender': ['Male'] * 10,
    'Age': [30] * 10,
    'Tenure': [3] * 10,           
    'Balance': [1000.0] * 10,
    'NumOfProducts': [1] * 10,
    'HasCrCard': [1] * 10,
    'IsActiveMember': [1] * 10,
    'EstimatedSalary': [50000.0] * 10,
    'Exited': [0, 1] * 5
}
    pd.DataFrame(data).to_csv(file_path, index=False)
    return str(file_path)

@pytest.fixture
def mock_config():
    return {
        "data": {
            "training_path": "",        # overwritten by the test
            "test_path": "",
        },
        "features": {
            "drop_columns": ["id", "CustomerId", "Surname"],
            "categorical": ["Geography", "Gender"],
            "numerical": [
                "CreditScore", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
            ],
            "target": "Exited",
        },
        "model": {
            "params": {
                "learning_rate": 0.05,
                "n_estimators": 100,
            }
            ,"path" : "model/model.pkl"
            
        }
    }
@pytest.fixture
def mock_df():
    return pd.DataFrame({
        'id': range(10),
        'CustomerId': range(10, 20),
        'Surname': ['Smith'] * 10,
        'CreditScore': [600] * 10,
        'Geography': ['France'] * 10,
        'Gender': ['Male'] * 10,
        'Age': [30] * 10,
        'Tenure': [3] * 10,
        'Balance': [1000.0] * 10,
        'NumOfProducts': [1] * 10,
        'HasCrCard': [1] * 10,
        'IsActiveMember': [1] * 10,
        'EstimatedSalary': [50000.0] * 10,
        'Exited': [0, 1] * 5
    })

@pytest.fixture
def mock_model():
    model = MagicMock()
    model.predict.return_value = np.array([1])
    model.predict_proba.return_value = np.array([[0.2, 0.8]])
    return model

@pytest.fixture(autouse=True)
def mock_mlflow():
    with patch("mlops_zoomcamp.train.mlflow") as mocked:
        mocked.start_run.return_value.__enter__ = MagicMock(return_value=None)
        mocked.start_run.return_value.__exit__ = MagicMock(return_value=False)
        yield mocked
