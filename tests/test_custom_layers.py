"""Unit tests for custom layers and feature engineering."""
import numpy as np
import pandas as pd
import tensorflow as tf
from src.models.custom_layers import PositionEmbedding
from fraud_detection import engineer_features


def test_position_embedding_layer():
    """Verifies that PositionEmbedding generates correct output tensor shapes."""
    batch_size = 4
    length = 30
    dim = 16
    
    layer = PositionEmbedding(length=length, dim=dim)
    dummy_input = tf.random.normal((batch_size, length, dim))
    output = layer(dummy_input)
    
    assert output.shape == (batch_size, length, dim)
    
    # Check config serialization
    config = layer.get_config()
    assert config["length"] == length
    assert config["dim"] == dim
    
    # Recreate from config
    new_layer = PositionEmbedding.from_config(config)
    assert new_layer.length == length
    assert new_layer.dim == dim


def test_feature_engineering():
    """Verifies cyclical time and log-amount feature generation."""
    sample_data = {
        "Time": [0.0, 43200.0, 86400.0],
        "Amount": [0.0, 100.0, 999.0],
        "V1": [0.1, 0.2, 0.3]
    }
    df = pd.DataFrame(sample_data)
    df_engineered = engineer_features(df)
    
    assert "Amount_log" in df_engineered.columns
    assert "Time_sin" in df_engineered.columns
    assert "Time_cos" in df_engineered.columns
    
    # Log amount check
    np.testing.assert_almost_equal(df_engineered["Amount_log"].iloc[0], 0.0)
    np.testing.assert_almost_equal(df_engineered["Amount_log"].iloc[1], np.log1p(100.0))
    
    # Cyclical bounds check (-1.0 to 1.0)
    assert df_engineered["Time_sin"].between(-1.01, 1.01).all()
    assert df_engineered["Time_cos"].between(-1.01, 1.01).all()
