"""
AutoML Engine - Automated model selection and hyperparameter tuning
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import joblib
import json
from datetime import datetime
from pathlib import Path

from sklearn.linear_model import LogisticRegression, Ridge, Lasso, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score
import optuna
from loguru import logger

from app.core.config import settings


class AutoMLEngine:
    """Automated Machine Learning Engine"""

    # Model registry
    CLASSIFICATION_MODELS = {
        "logistic_regression": LogisticRegression,
        "random_forest": RandomForestClassifier,
        "gradient_boosting": GradientBoostingClassifier,
        "xgboost": XGBClassifier,
        "lightgbm": LGBMClassifier,
        "catboost": CatBoostClassifier,
        "svm": SVC,
        "knn": KNeighborsClassifier,
    }

    REGRESSION_MODELS = {
        "linear_regression": LinearRegression,
        "ridge": Ridge,
        "lasso": Lasso,
        "random_forest": RandomForestRegressor,
        "gradient_boosting": GradientBoostingRegressor,
        "xgboost": XGBRegressor,
        "lightgbm": LGBMRegressor,
        "catboost": CatBoostRegressor,
        "svr": SVR,
        "knn": KNeighborsRegressor,
    }

    def __init__(
        self,
        problem_type: str,
        random_seed: int = None,
        cv_folds: int = None,
        max_trials: int = None,
    ):
        """
        Initialize AutoML engine

        Args:
            problem_type: 'classification' or 'regression'
            random_seed: Random seed for reproducibility
            cv_folds: Number of cross-validation folds
            max_trials: Maximum number of trials for hyperparameter tuning
        """
        self.problem_type = problem_type
        self.random_seed = random_seed or settings.RANDOM_SEED
        self.cv_folds = cv_folds or settings.CV_FOLDS
        self.max_trials = max_trials or settings.MAX_TRIALS

        self.models_registry = (
            self.CLASSIFICATION_MODELS
            if problem_type == "classification"
            else self.REGRESSION_MODELS
        )

        self.trained_models: Dict[str, Any] = {}
        self.model_scores: Dict[str, float] = {}
        self.best_model_name: Optional[str] = None
        self.best_model: Optional[Any] = None
        self.best_score: Optional[float] = None

    def get_default_params(self, model_name: str) -> Dict[str, Any]:
        """Get default parameters for a model"""
        defaults = {
            "random_forest": {
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_split": 2,
                "random_state": self.random_seed,
            },
            "xgboost": {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "random_state": self.random_seed,
            },
            "lightgbm": {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "random_state": self.random_seed,
                "verbose": -1,
            },
            "catboost": {
                "iterations": 100,
                "depth": 6,
                "learning_rate": 0.1,
                "random_state": self.random_seed,
                "verbose": False,
            },
            "logistic_regression": {
                "random_state": self.random_seed,
                "max_iter": 1000,
            },
            "gradient_boosting": {
                "n_estimators": 100,
                "max_depth": 3,
                "random_state": self.random_seed,
            },
        }
        return defaults.get(model_name, {"random_state": self.random_seed})

    def get_hyperparameter_space(self, model_name: str, trial: optuna.Trial) -> Dict[str, Any]:
        """Define hyperparameter search space for each model"""

        if model_name == "random_forest":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "random_state": self.random_seed,
            }

        elif model_name == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": self.random_seed,
            }

        elif model_name == "lightgbm":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "num_leaves": trial.suggest_int("num_leaves", 20, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": self.random_seed,
                "verbose": -1,
            }

        elif model_name == "catboost":
            return {
                "iterations": trial.suggest_int("iterations", 50, 300),
                "depth": trial.suggest_int("depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 10),
                "random_state": self.random_seed,
                "verbose": False,
            }

        elif model_name == "logistic_regression":
            return {
                "C": trial.suggest_float("C", 0.001, 10.0, log=True),
                "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
                "solver": "saga",
                "random_state": self.random_seed,
                "max_iter": 1000,
            }

        elif model_name == "gradient_boosting":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 50, 300),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "random_state": self.random_seed,
            }

        else:
            return self.get_default_params(model_name)

    def evaluate_model(
        self, model: Any, X_val: pd.DataFrame, y_val: pd.Series
    ) -> Dict[str, float]:
        """
        Evaluate model performance

        Args:
            model: Trained model
            X_val: Validation features
            y_val: Validation target

        Returns:
            Dictionary of metrics
        """
        y_pred = model.predict(X_val)

        if self.problem_type == "classification":
            metrics = {
                "accuracy": accuracy_score(y_val, y_pred),
                "precision": precision_score(y_val, y_pred, average="weighted", zero_division=0),
                "recall": recall_score(y_val, y_pred, average="weighted", zero_division=0),
                "f1": f1_score(y_val, y_pred, average="weighted", zero_division=0),
            }

            # Add ROC AUC for binary classification
            if len(np.unique(y_val)) == 2 and hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_val)[:, 1]
                metrics["roc_auc"] = roc_auc_score(y_val, y_proba)

        else:  # regression
            metrics = {
                "mse": mean_squared_error(y_val, y_pred),
                "rmse": np.sqrt(mean_squared_error(y_val, y_pred)),
                "mae": mean_absolute_error(y_val, y_pred),
                "r2": r2_score(y_val, y_pred),
            }

        return metrics

    def train_single_model(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        tune_hyperparameters: bool = True,
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Train a single model

        Args:
            model_name: Name of the model
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            tune_hyperparameters: Whether to tune hyperparameters

        Returns:
            Trained model and metrics
        """
        logger.info(f"Training {model_name}...")

        if tune_hyperparameters:
            # Hyperparameter tuning with Optuna
            def objective(trial):
                params = self.get_hyperparameter_space(model_name, trial)
                model_class = self.models_registry[model_name]
                model = model_class(**params)

                # Use cross-validation
                scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=self.cv_folds,
                    scoring="accuracy" if self.problem_type == "classification" else "r2",
                )
                return scores.mean()

            study = optuna.create_study(
                direction="maximize", study_name=f"{model_name}_optimization"
            )
            study.optimize(objective, n_trials=self.max_trials, show_progress_bar=False)

            # Train with best parameters
            best_params = study.best_params
            logger.info(f"Best parameters for {model_name}: {best_params}")

            model_class = self.models_registry[model_name]
            model = model_class(**best_params)
        else:
            # Train with default parameters
            params = self.get_default_params(model_name)
            model_class = self.models_registry[model_name]
            model = model_class(**params)

        # Train model
        model.fit(X_train, y_train)

        # Evaluate
        metrics = self.evaluate_model(model, X_val, y_val)

        logger.info(f"{model_name} metrics: {metrics}")

        return model, metrics

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        models_to_try: Optional[List[str]] = None,
        tune_hyperparameters: bool = True,
    ) -> Dict[str, Any]:
        """
        Train multiple models and select the best one

        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            models_to_try: List of model names to try (None = all)
            tune_hyperparameters: Whether to tune hyperparameters

        Returns:
            Dictionary with training results
        """
        logger.info("Starting AutoML training...")

        if models_to_try is None:
            models_to_try = list(self.models_registry.keys())
        else:
            # Validate model names
            invalid_models = [m for m in models_to_try if m not in self.models_registry]
            if invalid_models:
                raise ValueError(f"Invalid model names: {invalid_models}")

        results = {}

        for model_name in models_to_try:
            try:
                model, metrics = self.train_single_model(
                    model_name, X_train, y_train, X_val, y_val, tune_hyperparameters
                )

                self.trained_models[model_name] = model
                self.model_scores[model_name] = metrics

                # Store primary metric for comparison
                if self.problem_type == "classification":
                    primary_metric = metrics.get("f1", metrics.get("accuracy", 0))
                else:
                    primary_metric = metrics.get("r2", -metrics.get("rmse", float("inf")))

                results[model_name] = {
                    "model": model,
                    "metrics": metrics,
                    "primary_score": primary_metric,
                }

            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                continue

        # Select best model
        if results:
            best_model_name = max(results.keys(), key=lambda k: results[k]["primary_score"])
            self.best_model_name = best_model_name
            self.best_model = results[best_model_name]["model"]
            self.best_score = results[best_model_name]["primary_score"]

            logger.info(f"Best model: {best_model_name} (score: {self.best_score:.4f})")

        return results

    def save_model(
        self, model_id: str, metadata: Dict[str, Any], model_dir: str = None
    ) -> str:
        """
        Save trained model

        Args:
            model_id: Unique identifier for the model
            metadata: Model metadata
            model_dir: Directory to save model

        Returns:
            Path to saved model
        """
        if self.best_model is None:
            raise ValueError("No trained model to save")

        model_dir = model_dir or settings.MODELS_DIR
        model_path = Path(model_dir) / f"{model_id}.joblib"
        metadata_path = Path(model_dir) / f"{model_id}_metadata.json"

        # Save model
        joblib.dump(self.best_model, model_path)
        logger.info(f"Model saved to {model_path}")

        # Save metadata
        metadata.update(
            {
                "model_id": model_id,
                "best_model_name": self.best_model_name,
                "best_score": self.best_score,
                "problem_type": self.problem_type,
                "saved_at": datetime.now().isoformat(),
            }
        )

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Metadata saved to {metadata_path}")

        return str(model_path)

    @staticmethod
    def load_model(model_id: str, model_dir: str = None) -> Tuple[Any, Dict[str, Any]]:
        """
        Load a trained model

        Args:
            model_id: Model identifier
            model_dir: Directory containing the model

        Returns:
            Loaded model and metadata
        """
        model_dir = model_dir or settings.MODELS_DIR
        model_path = Path(model_dir) / f"{model_id}.joblib"
        metadata_path = Path(model_dir) / f"{model_id}_metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        # Load model
        model = joblib.load(model_path)

        # Load metadata
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

        return model, metadata
