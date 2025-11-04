"""
Schemas for model prediction
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class PredictionRequest(BaseModel):
    """Request schema for predictions"""
    model_id: str = Field(..., description="ID of the trained model to use")
    data: List[Dict[str, Any]] = Field(..., description="Input data for prediction")

    class Config:
        json_schema_extra = {
            "example": {
                "model_id": "jira_priority_20231104_abc123",
                "data": [
                    {
                        "issue_type": "Bug",
                        "reporter": "john.doe",
                        "assignee": "jane.smith",
                        "components": "Backend"
                    }
                ]
            }
        }


class PredictionResponse(BaseModel):
    """Response schema for predictions"""
    model_id: str
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None  # For classification
    prediction_time: float  # in seconds


class BatchPredictionRequest(BaseModel):
    """Request for batch predictions"""
    model_id: str
    data_source: str  # azure_devops, jira, or file_path
    query: Optional[str] = None  # Query for data source
    file_path: Optional[str] = None  # Path to CSV/JSON file


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions"""
    job_id: str
    status: str
    message: str
    total_records: int
    predictions_file: Optional[str] = None
