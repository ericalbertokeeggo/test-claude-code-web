"""
Training service that orchestrates the complete ML pipeline
"""
import pandas as pd
from typing import Dict, Any, Optional
from datetime import datetime
import uuid
from loguru import logger

from app.data_connectors.azure_devops import AzureDevOpsConnector
from app.data_connectors.jira_connector import JiraConnector
from app.ml_engine.preprocessing import DataPreprocessor
from app.ml_engine.automl import AutoMLEngine
from app.schemas.training import TrainingRequest, TrainingResponse, TrainingStatus, ModelInfo


class TrainingService:
    """Service to handle model training workflows"""

    def __init__(self):
        """Initialize training service"""
        self.jobs: Dict[str, TrainingStatus] = {}

    def _fetch_data(self, request: TrainingRequest) -> pd.DataFrame:
        """
        Fetch data from specified source

        Args:
            request: Training request

        Returns:
            DataFrame with data
        """
        logger.info(f"Fetching data from {request.data_source}")

        if request.data_source == "azure_devops":
            connector = AzureDevOpsConnector()
            df = connector.get_work_items(request.azure_devops_query)

        elif request.data_source == "jira":
            connector = JiraConnector()
            df = connector.get_issues(request.jira_jql)

        elif request.data_source == "custom":
            if not request.custom_data:
                raise ValueError("custom_data must be provided for custom data source")
            df = pd.DataFrame(request.custom_data)

        else:
            raise ValueError(f"Unknown data source: {request.data_source}")

        logger.info(f"Fetched {len(df)} records")
        return df

    def _update_job_status(
        self,
        job_id: str,
        status: str,
        progress: float,
        current_step: str,
        error_message: Optional[str] = None,
        best_model: Optional[str] = None,
        best_score: Optional[float] = None,
    ):
        """Update job status"""
        if job_id in self.jobs:
            job = self.jobs[job_id]
            job.status = status
            job.progress = progress
            job.current_step = current_step
            job.error_message = error_message
            job.best_model = best_model
            job.best_score = best_score

            if status == "completed":
                job.completed_at = datetime.now().isoformat()

    def train_model(self, request: TrainingRequest) -> TrainingResponse:
        """
        Start model training job

        Args:
            request: Training request

        Returns:
            Training response with job ID
        """
        # Generate job ID
        job_id = f"{request.job_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        # Create job status
        job_status = TrainingStatus(
            job_id=job_id,
            job_name=request.job_name,
            status="pending",
            progress=0.0,
            current_step="Initializing",
            started_at=datetime.now().isoformat(),
        )
        self.jobs[job_id] = job_status

        try:
            # Step 1: Fetch data
            self._update_job_status(job_id, "running", 10.0, "Fetching data")
            df = self._fetch_data(request)

            # Validate target column
            if request.target_column not in df.columns:
                raise ValueError(
                    f"Target column '{request.target_column}' not found in data. "
                    f"Available columns: {df.columns.tolist()}"
                )

            # Step 2: Preprocess data
            self._update_job_status(job_id, "running", 30.0, "Preprocessing data")
            preprocessor = DataPreprocessor()

            preprocessed_data = preprocessor.preprocess_pipeline(
                df=df,
                target_column=request.target_column,
                categorical_columns=request.categorical_columns,
                datetime_columns=request.datetime_columns,
                handle_imbalance=request.handle_imbalance,
                test_size=request.test_size,
                validation_size=request.validation_size,
            )

            X_train = preprocessed_data["X_train"]
            X_val = preprocessed_data["X_val"]
            X_test = preprocessed_data["X_test"]
            y_train = preprocessed_data["y_train"]
            y_val = preprocessed_data["y_val"]
            y_test = preprocessed_data["y_test"]

            # Step 3: Train models
            self._update_job_status(job_id, "running", 50.0, "Training models")

            automl = AutoMLEngine(
                problem_type=request.problem_type,
                cv_folds=request.cv_folds,
                max_trials=request.max_trials,
            )

            results = automl.train_all_models(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                models_to_try=request.models_to_try,
                tune_hyperparameters=True,
            )

            # Step 4: Evaluate on test set
            self._update_job_status(job_id, "running", 80.0, "Evaluating best model")

            test_metrics = automl.evaluate_model(automl.best_model, X_test, y_test)
            logger.info(f"Test set metrics: {test_metrics}")

            # Step 5: Save model
            self._update_job_status(job_id, "running", 90.0, "Saving model")

            metadata = {
                "job_name": request.job_name,
                "data_source": request.data_source,
                "target_column": request.target_column,
                "feature_columns": preprocessed_data["feature_names"],
                "n_samples_train": len(X_train),
                "n_samples_val": len(X_val),
                "n_samples_test": len(X_test),
                "test_metrics": test_metrics,
                "all_models_scores": {
                    name: res["metrics"] for name, res in results.items()
                },
            }

            model_path = automl.save_model(job_id, metadata)

            # Complete job
            self._update_job_status(
                job_id=job_id,
                status="completed",
                progress=100.0,
                current_step="Completed",
                best_model=automl.best_model_name,
                best_score=automl.best_score,
            )

            logger.info(f"Training job {job_id} completed successfully")

            return TrainingResponse(
                job_id=job_id,
                status="completed",
                message=f"Model trained successfully. Best model: {automl.best_model_name}",
                created_at=job_status.started_at,
            )

        except Exception as e:
            logger.error(f"Error in training job {job_id}: {e}")
            self._update_job_status(
                job_id=job_id,
                status="failed",
                progress=0.0,
                current_step="Failed",
                error_message=str(e),
            )

            return TrainingResponse(
                job_id=job_id,
                status="failed",
                message=f"Training failed: {str(e)}",
                created_at=job_status.started_at,
            )

    def get_job_status(self, job_id: str) -> Optional[TrainingStatus]:
        """
        Get status of a training job

        Args:
            job_id: Job identifier

        Returns:
            Job status or None if not found
        """
        return self.jobs.get(job_id)

    def list_jobs(self) -> list[TrainingStatus]:
        """
        List all training jobs

        Returns:
            List of job statuses
        """
        return list(self.jobs.values())

    def get_model_info(self, model_id: str) -> ModelInfo:
        """
        Get information about a trained model

        Args:
            model_id: Model identifier

        Returns:
            Model information
        """
        try:
            model, metadata = AutoMLEngine.load_model(model_id)

            return ModelInfo(
                model_id=model_id,
                model_name=metadata.get("job_name", "Unknown"),
                problem_type=metadata.get("problem_type", "Unknown"),
                algorithm=metadata.get("best_model_name", "Unknown"),
                score=metadata.get("best_score", 0.0),
                metrics=metadata.get("test_metrics", {}),
                training_date=metadata.get("saved_at", "Unknown"),
                data_source=metadata.get("data_source", "Unknown"),
            )

        except Exception as e:
            logger.error(f"Error loading model info for {model_id}: {e}")
            raise
