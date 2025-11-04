"""
API routes for the AutoML application
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks
from typing import List, Dict, Any
from loguru import logger

from app.schemas.training import (
    TrainingRequest,
    TrainingResponse,
    TrainingStatus,
    ModelInfo,
)
from app.schemas.prediction import PredictionRequest, PredictionResponse
from app.services.training_service import TrainingService
from app.services.prediction_service import PredictionService

# Create router
router = APIRouter()

# Initialize services
training_service = TrainingService()
prediction_service = PredictionService()


@router.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AutoML Engine API",
        "version": "1.0.0",
        "endpoints": {
            "training": "/api/train",
            "prediction": "/api/predict",
            "jobs": "/api/jobs",
            "models": "/api/models",
        },
    }


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


# Training endpoints
@router.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest, background_tasks: BackgroundTasks):
    """
    Start a model training job

    Args:
        request: Training request configuration
        background_tasks: FastAPI background tasks

    Returns:
        Training response with job ID
    """
    try:
        logger.info(f"Received training request: {request.job_name}")

        # Start training in background
        def train():
            training_service.train_model(request)

        background_tasks.add_task(train)

        # Return immediate response
        return TrainingResponse(
            job_id="pending",
            status="queued",
            message="Training job queued successfully",
            created_at="pending",
        )

    except Exception as e:
        logger.error(f"Error starting training job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/jobs", response_model=List[TrainingStatus])
async def list_training_jobs():
    """
    List all training jobs

    Returns:
        List of training job statuses
    """
    try:
        jobs = training_service.list_jobs()
        return jobs
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/jobs/{job_id}", response_model=TrainingStatus)
async def get_job_status(job_id: str):
    """
    Get status of a specific training job

    Args:
        job_id: Job identifier

    Returns:
        Job status
    """
    try:
        status = training_service.get_job_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        return status
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{model_id}", response_model=ModelInfo)
async def get_model_info(model_id: str):
    """
    Get information about a trained model

    Args:
        model_id: Model identifier

    Returns:
        Model information
    """
    try:
        info = training_service.get_model_info(model_id)
        return info
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Prediction endpoints
@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make predictions using a trained model

    Args:
        request: Prediction request with model ID and data

    Returns:
        Predictions
    """
    try:
        logger.info(f"Received prediction request for model {request.model_id}")
        response = prediction_service.predict(request)
        return response
    except FileNotFoundError:
        raise HTTPException(
            status_code=404, detail=f"Model {request.model_id} not found"
        )
    except Exception as e:
        logger.error(f"Error making predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{model_id}/feature-importance")
async def get_feature_importance(model_id: str) -> Dict[str, float]:
    """
    Get feature importance for a trained model

    Args:
        model_id: Model identifier

    Returns:
        Feature importance scores
    """
    try:
        importance = prediction_service.get_feature_importance(model_id)
        return importance
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")
    except Exception as e:
        logger.error(f"Error getting feature importance: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/models/{model_id}/unload")
async def unload_model(model_id: str):
    """
    Unload a model from memory

    Args:
        model_id: Model identifier

    Returns:
        Success message
    """
    try:
        success = prediction_service.unload_model(model_id)
        if success:
            return {"message": f"Model {model_id} unloaded successfully"}
        else:
            return {"message": f"Model {model_id} was not loaded"}
    except Exception as e:
        logger.error(f"Error unloading model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/loaded")
async def list_loaded_models() -> List[str]:
    """
    List all currently loaded models

    Returns:
        List of loaded model IDs
    """
    try:
        models = prediction_service.list_loaded_models()
        return models
    except Exception as e:
        logger.error(f"Error listing loaded models: {e}")
        raise HTTPException(status_code=500, detail=str(e))
