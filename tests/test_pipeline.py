import pytest
import pandas as pd
from mlops_zoomcamp.pipeline import get_pipeline
from mlops_zoomcamp.utils.io import load_config
from mlops_zoomcamp.train import run_training

def test_run_training_smoke(mock_csv, mock_config):
    mock_config['data']['training_path'] = mock_csv
    
    try:
        model = run_training(mock_config)
        assert model is not None
    except Exception as e:
        pytest.fail(f"Training crashed on mini-dataset: {e}")
