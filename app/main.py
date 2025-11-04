"""
Main FastAPI application for AutoML Engine
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import sys

from app.core.config import settings
from app.api.routes import router

# Configure logging
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO" if not settings.DEBUG else "DEBUG",
)

# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
    ## AutoML Engine API

    Automated Machine Learning engine for training and serving ML models using data from:
    - Azure DevOps (work items, commits, pull requests)
    - Jira (issues, sprints)
    - Custom data sources

    ### Features:
    - 🤖 Automated model selection and hyperparameter tuning
    - 📊 Support for classification and regression problems
    - 🔄 Complete preprocessing pipeline
    - 📈 Multiple ML algorithms (Random Forest, XGBoost, LightGBM, CatBoost, etc.)
    - 🎯 Cross-validation and model evaluation
    - 💾 Model persistence and versioning
    - 🚀 Fast predictions with model caching

    ### Workflow:
    1. **Train**: Submit training job with data source and configuration
    2. **Monitor**: Check job status and progress
    3. **Predict**: Use trained models for predictions
    4. **Analyze**: Get model metrics and feature importance
    """,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router, prefix="/api", tags=["AutoML"])


@app.on_event("startup")
async def startup_event():
    """Startup event handler"""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"Debug mode: {settings.DEBUG}")
    logger.info(f"Models directory: {settings.MODELS_DIR}")


@app.on_event("shutdown")
async def shutdown_event():
    """Shutdown event handler"""
    logger.info(f"Shutting down {settings.APP_NAME}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info",
    )
