"""
Prediction service for serving trained models
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import time
from loguru import logger

from app.ml_engine.automl import AutoMLEngine
from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)


class PredictionService:
    """Service to handle model predictions"""

    def __init__(self):
        """Initialize prediction service"""
        self.loaded_models: Dict[str, Tuple[Any, Dict[str, Any]]] = {}

    def _load_model_if_needed(self, model_id: str) -> Tuple[Any, Dict[str, Any]]:
        """
        Load model if not already loaded

        Args:
            model_id: Model identifier

        Returns:
            Loaded model and metadata
        """
        if model_id not in self.loaded_models:
            logger.info(f"Loading model {model_id}")
            model, metadata = AutoMLEngine.load_model(model_id)
            self.loaded_models[model_id] = (model, metadata)
        else:
            logger.info(f"Using cached model {model_id}")

        return self.loaded_models[model_id]

    def predict(self, request: PredictionRequest) -> PredictionResponse:
        """
        Make predictions using a trained model

        Args:
            request: Prediction request

        Returns:
            Prediction response
        """
        start_time = time.time()

        try:
            # Load model
            model, metadata = self._load_model_if_needed(request.model_id)

            # Convert input data to DataFrame
            df = pd.DataFrame(request.data)

            # Make predictions
            predictions = model.predict(df)

            # Convert predictions to list
            predictions_list = predictions.tolist()

            # Get probabilities for classification
            probabilities = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(df)
                probabilities = proba.tolist()

            prediction_time = time.time() - start_time

            logger.info(
                f"Made {len(predictions)} predictions in {prediction_time:.3f} seconds"
            )

            return PredictionResponse(
                model_id=request.model_id,
                predictions=predictions_list,
                probabilities=probabilities,
                prediction_time=prediction_time,
            )

        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            raise

    def predict_batch(self, request: BatchPredictionRequest) -> BatchPredictionResponse:
        """
        Make batch predictions

        Args:
            request: Batch prediction request

        Returns:
            Batch prediction response
        """
        # TODO: Implement batch prediction from data sources
        # This would involve:
        # 1. Fetching data from the specified source
        # 2. Making predictions on the entire dataset
        # 3. Saving results to a file
        # 4. Returning the file path

        raise NotImplementedError("Batch prediction not yet implemented")

    def get_feature_importance(self, model_id: str) -> Dict[str, float]:
        """
        Get feature importance for a trained model

        Args:
            model_id: Model identifier

        Returns:
            Dictionary mapping feature names to importance scores
        """
        try:
            model, metadata = self._load_model_if_needed(model_id)

            feature_names = metadata.get("feature_columns", [])

            # Get feature importance if available
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                feature_importance = dict(zip(feature_names, importances.tolist()))

                # Sort by importance
                feature_importance = dict(
                    sorted(
                        feature_importance.items(), key=lambda x: x[1], reverse=True
                    )
                )

                return feature_importance

            elif hasattr(model, "coef_"):
                # For linear models
                coefficients = np.abs(model.coef_)
                if len(coefficients.shape) > 1:
                    coefficients = coefficients.mean(axis=0)

                feature_importance = dict(zip(feature_names, coefficients.tolist()))
                feature_importance = dict(
                    sorted(
                        feature_importance.items(), key=lambda x: x[1], reverse=True
                    )
                )

                return feature_importance

            else:
                logger.warning(f"Model {model_id} does not support feature importance")
                return {}

        except Exception as e:
            logger.error(f"Error getting feature importance: {e}")
            raise

    def unload_model(self, model_id: str) -> bool:
        """
        Unload a model from memory

        Args:
            model_id: Model identifier

        Returns:
            True if model was unloaded, False if not loaded
        """
        if model_id in self.loaded_models:
            del self.loaded_models[model_id]
            logger.info(f"Unloaded model {model_id}")
            return True
        return False

    def list_loaded_models(self) -> List[str]:
        """
        List all loaded models

        Returns:
            List of model IDs
        """
        return list(self.loaded_models.keys())
