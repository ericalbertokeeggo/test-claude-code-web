"""
Configuration settings for the AutoML application
"""
from pydantic_settings import BaseSettings
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings"""

    # Application
    APP_NAME: str = "AutoML Engine"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Azure DevOps
    AZURE_DEVOPS_ORG_URL: Optional[str] = None
    AZURE_DEVOPS_PAT: Optional[str] = None
    AZURE_DEVOPS_PROJECT: Optional[str] = None

    # Jira
    JIRA_URL: Optional[str] = None
    JIRA_EMAIL: Optional[str] = None
    JIRA_API_TOKEN: Optional[str] = None

    # Paths
    MODELS_DIR: str = "./data/models"
    DATA_DIR: str = "./data"
    RAW_DATA_DIR: str = "./data/raw"
    PROCESSED_DATA_DIR: str = "./data/processed"

    # ML Settings
    RANDOM_SEED: int = 42
    TEST_SIZE: float = 0.2
    VALIDATION_SIZE: float = 0.2
    CV_FOLDS: int = 5
    MAX_TRIALS: int = 50

    # Database
    DATABASE_URL: str = "sqlite:///./automl.db"

    class Config:
        env_file = ".env"
        case_sensitive = True


# Create settings instance
settings = Settings()

# Create necessary directories
os.makedirs(settings.MODELS_DIR, exist_ok=True)
os.makedirs(settings.RAW_DATA_DIR, exist_ok=True)
os.makedirs(settings.PROCESSED_DATA_DIR, exist_ok=True)
