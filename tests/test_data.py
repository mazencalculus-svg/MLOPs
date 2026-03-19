import pytest
import pandas as pd
from mlops_zoomcamp.pipeline import get_pipeline
from mlops_zoomcamp.utils.io import load_config


def test_pipeline_initialization(mock_config):

    cat = mock_config['features']['categorical']
    num = mock_config['features']['numerical']
    
    pipeline = get_pipeline(cat, num)
    
    assert "prep" in pipeline.named_steps
    assert "model" in pipeline.named_steps

def test_pipeline_prediction_flow(mock_config, mock_df):
    cat = mock_config['features']['categorical']
    num = mock_config['features']['numerical']
    
    pipeline = get_pipeline(cat, num)
    
    X = mock_df.drop(columns=['Exited'])
    y = mock_df['Exited']
    
    pipeline.fit(X, y)
    predictions = pipeline.predict(X)
    
    assert len(predictions) == 10