"""
Tests for preprocessing module
"""
import pytest
import pandas as pd
import numpy as np
from app.ml_engine.preprocessing import DataPreprocessor


@pytest.fixture
def sample_dataframe():
    """Create a sample dataframe for testing"""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "num1": np.random.randn(100),
            "num2": np.random.randn(100),
            "cat1": np.random.choice(["A", "B", "C"], 100),
            "cat2": np.random.choice(["X", "Y"], 100),
            "target": np.random.choice([0, 1], 100),
        }
    )


def test_clean_data(sample_dataframe):
    """Test data cleaning"""
    preprocessor = DataPreprocessor()

    # Add duplicate rows
    df_with_dupes = pd.concat([sample_dataframe, sample_dataframe.head(10)])

    cleaned = preprocessor.clean_data(df_with_dupes)

    assert len(cleaned) == len(sample_dataframe)
    assert cleaned.duplicated().sum() == 0


def test_handle_missing_values():
    """Test missing value handling"""
    preprocessor = DataPreprocessor()

    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, np.nan, 4.0, 5.0],
            "cat": ["A", "B", None, "A", "B"],
        }
    )

    result = preprocessor.handle_missing_values(df)

    assert result["num"].isnull().sum() == 0
    assert result["cat"].isnull().sum() == 0


def test_encode_categorical_features(sample_dataframe):
    """Test categorical encoding"""
    preprocessor = DataPreprocessor()

    df = sample_dataframe.drop(columns=["target"])
    encoded = preprocessor.encode_categorical_features(df, ["cat1", "cat2"])

    # Check that categorical columns are transformed
    assert "cat1" not in encoded.columns or encoded["cat1"].dtype in [
        np.int64,
        np.int32,
    ]


def test_split_data(sample_dataframe):
    """Test train/val/test split"""
    preprocessor = DataPreprocessor()

    X = sample_dataframe.drop(columns=["target"])
    y = sample_dataframe["target"]

    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(
        X, y, test_size=0.2, validation_size=0.2
    )

    # Check sizes
    total_samples = len(sample_dataframe)
    assert len(X_train) + len(X_val) + len(X_test) == total_samples
    assert len(y_train) == len(X_train)
    assert len(y_val) == len(X_val)
    assert len(y_test) == len(X_test)


def test_preprocess_pipeline(sample_dataframe):
    """Test complete preprocessing pipeline"""
    preprocessor = DataPreprocessor()

    result = preprocessor.preprocess_pipeline(
        df=sample_dataframe,
        target_column="target",
        categorical_columns=["cat1", "cat2"],
        test_size=0.2,
        validation_size=0.2,
    )

    # Check that all required keys are present
    assert "X_train" in result
    assert "X_val" in result
    assert "X_test" in result
    assert "y_train" in result
    assert "y_val" in result
    assert "y_test" in result
    assert "feature_names" in result
    assert "preprocessor" in result

    # Check data types
    assert isinstance(result["X_train"], pd.DataFrame)
    assert isinstance(result["y_train"], pd.Series)
