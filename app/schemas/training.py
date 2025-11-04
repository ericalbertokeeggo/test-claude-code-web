"""
Schemas for model training
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any
from enum import Enum


class ProblemType(str, Enum):
    """Machine Learning problem types"""
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    TIME_SERIES = "time_series"


class DataSource(str, Enum):
    """Data source types"""
    AZURE_DEVOPS = "azure_devops"
    JIRA = "jira"
    CUSTOM = "custom"


class TrainingRequest(BaseModel):
    """Request schema for model training"""
    job_name: str = Field(..., description="Name for this training job")
    problem_type: ProblemType = Field(..., description="Type of ML problem")
    data_source: DataSource = Field(..., description="Source of training data")
    target_column: str = Field(..., description="Target variable to predict")

    # Data source specific configs
    azure_devops_query: Optional[str] = None
    jira_jql: Optional[str] = None
    custom_data: Optional[List[Dict[str, Any]]] = None

    # Feature engineering
    feature_columns: Optional[List[str]] = None
    categorical_columns: Optional[List[str]] = None
    datetime_columns: Optional[List[str]] = None

    # Training parameters
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    validation_size: float = Field(default=0.2, ge=0.1, le=0.4)
    cv_folds: int = Field(default=5, ge=2, le=10)
    max_trials: int = Field(default=50, ge=10, le=200)

    # Model selection
    models_to_try: Optional[List[str]] = None  # If None, try all

    # AutoML settings
    optimize_metric: Optional[str] = None  # accuracy, f1, rmse, etc.
    handle_imbalance: bool = True
    feature_selection: bool = True

    class Config:
        json_schema_extra = {
            "example": {
                "job_name": "jira_ticket_priority_prediction",
                "problem_type": "classification",
                "data_source": "jira",
                "target_column": "priority",
                "jira_jql": "project = MYPROJ AND status = Done",
                "feature_columns": ["issue_type", "reporter", "assignee", "components"],
                "test_size": 0.2,
                "cv_folds": 5
            }
        }


class TrainingResponse(BaseModel):
    """Response schema for training job"""
    job_id: str
    status: str
    message: str
    created_at: str


class TrainingStatus(BaseModel):
    """Training job status"""
    job_id: str
    job_name: str
    status: str  # pending, running, completed, failed
    progress: float  # 0-100
    current_step: str
    best_model: Optional[str] = None
    best_score: Optional[float] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error_message: Optional[str] = None


class ModelInfo(BaseModel):
    """Information about a trained model"""
    model_id: str
    model_name: str
    problem_type: str
    algorithm: str
    score: float
    metrics: Dict[str, float]
    feature_importance: Optional[Dict[str, float]] = None
    training_date: str
    data_source: str
