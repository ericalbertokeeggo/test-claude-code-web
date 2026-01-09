"""
Data preprocessing pipeline for AutoML
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from loguru import logger
from app.core.config import settings


class DataPreprocessor:
    """Handles all data preprocessing steps"""

    def __init__(self, random_seed: int = None):
        """
        Initialize preprocessor

        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed or settings.RANDOM_SEED
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: Optional[StandardScaler] = None
        self.feature_names: List[str] = []
        self.target_name: str = ""
        self.categorical_columns: List[str] = []
        self.numerical_columns: List[str] = []

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean raw data

        Args:
            df: Input DataFrame

        Returns:
            Cleaned DataFrame
        """
        logger.info(f"Cleaning data: {df.shape}")

        # Remove duplicate rows
        initial_rows = len(df)
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_rows - len(df)} duplicate rows")

        # Remove columns with all missing values
        df = df.dropna(axis=1, how="all")

        # Remove columns with all same values (no variance)
        nunique = df.nunique()
        cols_to_drop = nunique[nunique == 1].index
        df = df.drop(columns=cols_to_drop)
        if len(cols_to_drop) > 0:
            logger.info(f"Removed {len(cols_to_drop)} columns with no variance")

        return df

    def handle_missing_values(
        self, df: pd.DataFrame, strategy: str = "auto"
    ) -> pd.DataFrame:
        """
        Handle missing values

        Args:
            df: Input DataFrame
            strategy: Strategy for imputation (auto, mean, median, most_frequent)

        Returns:
            DataFrame with imputed values
        """
        logger.info("Handling missing values")

        # Identify columns with missing values
        missing_cols = df.columns[df.isnull().any()].tolist()

        if not missing_cols:
            logger.info("No missing values found")
            return df

        logger.info(f"Found {len(missing_cols)} columns with missing values")

        # Separate numerical and categorical columns
        numerical_cols = df[missing_cols].select_dtypes(
            include=[np.number]
        ).columns.tolist()
        categorical_cols = df[missing_cols].select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        # Impute numerical columns
        if numerical_cols:
            if strategy == "auto":
                num_strategy = "median"
            else:
                num_strategy = strategy

            imputer = SimpleImputer(strategy=num_strategy)
            df[numerical_cols] = imputer.fit_transform(df[numerical_cols])
            logger.info(f"Imputed {len(numerical_cols)} numerical columns")

        # Impute categorical columns
        if categorical_cols:
            imputer = SimpleImputer(strategy="most_frequent")
            df[categorical_cols] = imputer.fit_transform(df[categorical_cols])
            logger.info(f"Imputed {len(categorical_cols)} categorical columns")

        return df

    def encode_categorical_features(
        self, df: pd.DataFrame, categorical_columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Encode categorical features

        Args:
            df: Input DataFrame
            categorical_columns: List of categorical column names

        Returns:
            DataFrame with encoded features
        """
        logger.info("Encoding categorical features")

        # Auto-detect categorical columns if not provided
        if categorical_columns is None:
            categorical_columns = df.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()

        if not categorical_columns:
            logger.info("No categorical columns found")
            return df

        self.categorical_columns = categorical_columns
        logger.info(f"Encoding {len(categorical_columns)} categorical columns")

        # Collect all dummy DataFrames to concatenate once at the end (more efficient)
        dummy_dfs = []
        cols_to_drop = []

        for col in categorical_columns:
            if col not in df.columns:
                continue

            # Use Label Encoding for columns with many categories or ordinal data
            # For binary or low cardinality, we can use Label Encoding
            unique_values = df[col].nunique()

            if unique_values <= 10:
                # Use One-Hot Encoding for low cardinality
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                dummy_dfs.append(dummies)
                cols_to_drop.append(col)
                logger.info(f"One-hot encoded '{col}' ({unique_values} categories)")
            else:
                # Use Label Encoding for high cardinality
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                logger.info(f"Label encoded '{col}' ({unique_values} categories)")

        # Perform a single concatenation and drop operation for better performance
        if dummy_dfs:
            df = pd.concat([df] + dummy_dfs, axis=1)
            df = df.drop(columns=cols_to_drop)

        return df

    def engineer_datetime_features(
        self, df: pd.DataFrame, datetime_columns: List[str]
    ) -> pd.DataFrame:
        """
        Engineer features from datetime columns

        Args:
            df: Input DataFrame
            datetime_columns: List of datetime column names

        Returns:
            DataFrame with engineered datetime features
        """
        logger.info(f"Engineering datetime features from {len(datetime_columns)} columns")

        for col in datetime_columns:
            if col not in df.columns:
                continue

            # Convert to datetime
            df[col] = pd.to_datetime(df[col], errors="coerce")

            # Extract features
            df[f"{col}_year"] = df[col].dt.year
            df[f"{col}_month"] = df[col].dt.month
            df[f"{col}_day"] = df[col].dt.day
            df[f"{col}_dayofweek"] = df[col].dt.dayofweek
            df[f"{col}_quarter"] = df[col].dt.quarter
            df[f"{col}_weekofyear"] = df[col].dt.isocalendar().week

            # Drop original datetime column
            df = df.drop(columns=[col])

        return df

    def scale_features(
        self, X: pd.DataFrame, scaler_type: str = "standard"
    ) -> pd.DataFrame:
        """
        Scale numerical features

        Args:
            X: Feature DataFrame
            scaler_type: Type of scaler (standard, minmax)

        Returns:
            Scaled features
        """
        logger.info(f"Scaling features using {scaler_type} scaler")

        # Identify numerical columns
        self.numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()

        if not self.numerical_columns:
            logger.info("No numerical columns to scale")
            return X

        # Initialize scaler
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")

        # Scale only numerical columns
        X[self.numerical_columns] = self.scaler.fit_transform(X[self.numerical_columns])

        return X

    def handle_imbalanced_data(
        self, X: pd.DataFrame, y: pd.Series, method: str = "smote"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Handle imbalanced datasets

        Args:
            X: Features
            y: Target
            method: Balancing method (smote, undersample, oversample)

        Returns:
            Balanced X and y
        """
        # Check if data is imbalanced
        class_counts = y.value_counts()
        imbalance_ratio = class_counts.max() / class_counts.min()

        if imbalance_ratio < 1.5:
            logger.info(f"Data is balanced (ratio: {imbalance_ratio:.2f})")
            return X, y

        logger.info(f"Handling imbalanced data (ratio: {imbalance_ratio:.2f})")
        logger.info(f"Original class distribution:\n{class_counts}")

        if method == "smote":
            # SMOTE for oversampling minority class
            smote = SMOTE(random_state=self.random_seed)
            X, y = smote.fit_resample(X, y)
        elif method == "undersample":
            # Random undersampling of majority class
            rus = RandomUnderSampler(random_state=self.random_seed)
            X, y = rus.fit_resample(X, y)
        elif method == "combined":
            # Combine over and undersampling
            over = SMOTE(sampling_strategy=0.5, random_state=self.random_seed)
            under = RandomUnderSampler(sampling_strategy=0.8, random_state=self.random_seed)
            pipeline = ImbPipeline(steps=[("over", over), ("under", under)])
            X, y = pipeline.fit_resample(X, y)

        logger.info(f"Balanced class distribution:\n{pd.Series(y).value_counts()}")
        return X, y

    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = None,
        validation_size: float = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Split data into train, validation, and test sets

        Args:
            X: Features
            y: Target
            test_size: Proportion for test set
            validation_size: Proportion for validation set

        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        test_size = test_size or settings.TEST_SIZE
        validation_size = validation_size or settings.VALIDATION_SIZE

        logger.info(
            f"Splitting data: train={1-test_size-validation_size:.2f}, "
            f"val={validation_size:.2f}, test={test_size:.2f}"
        )

        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed, stratify=y
        )

        # Second split: separate train and validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_size_adjusted,
            random_state=self.random_seed,
            stratify=y_temp,
        )

        logger.info(
            f"Split sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

    def preprocess_pipeline(
        self,
        df: pd.DataFrame,
        target_column: str,
        categorical_columns: Optional[List[str]] = None,
        datetime_columns: Optional[List[str]] = None,
        handle_imbalance: bool = True,
        test_size: float = None,
        validation_size: float = None,
    ) -> Dict[str, Any]:
        """
        Complete preprocessing pipeline

        Args:
            df: Input DataFrame
            target_column: Name of target column
            categorical_columns: List of categorical columns
            datetime_columns: List of datetime columns
            handle_imbalance: Whether to handle imbalanced data
            test_size: Test set size
            validation_size: Validation set size

        Returns:
            Dictionary with preprocessed data and metadata
        """
        logger.info("Starting preprocessing pipeline")

        # Store target name
        self.target_name = target_column

        # Clean data
        df = self.clean_data(df)

        # Separate features and target
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")

        y = df[target_column]
        X = df.drop(columns=[target_column])

        # Handle datetime features
        if datetime_columns:
            X = self.engineer_datetime_features(X, datetime_columns)

        # Handle missing values
        X = self.handle_missing_values(X)

        # Encode categorical features
        X = self.encode_categorical_features(X, categorical_columns)

        # Store feature names
        self.feature_names = X.columns.tolist()

        # Scale features
        X = self.scale_features(X)

        # Handle imbalanced data
        if handle_imbalance and len(y.unique()) <= 10:  # Only for classification
            X, y = self.handle_imbalanced_data(X, y)

        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
            X, y, test_size, validation_size
        )

        logger.info("Preprocessing pipeline completed")

        return {
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
            "feature_names": self.feature_names,
            "preprocessor": self,
        }
