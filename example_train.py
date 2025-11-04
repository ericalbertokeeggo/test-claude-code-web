"""
Example script to demonstrate AutoML Engine usage
"""
import requests
import time
import json
from sklearn.datasets import make_classification
import pandas as pd


def main():
    # API URL
    API_URL = "http://localhost:8000/api"

    print("=" * 60)
    print("AutoML Engine - Example Training Script")
    print("=" * 60)

    # Check if API is running
    try:
        response = requests.get(f"{API_URL}/health")
        print(f"\n✓ API is running: {response.json()}")
    except requests.exceptions.ConnectionError:
        print("\n✗ Error: API is not running. Please start the server first:")
        print("  uvicorn app.main:app --reload")
        return

    # Create sample data
    print("\n1. Creating sample dataset...")
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        random_state=42,
    )

    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
    df["target"] = y

    # Add some categorical features
    df["category_A"] = ["cat1", "cat2", "cat3"] * (len(df) // 3) + ["cat1"]
    df["category_B"] = ["type1", "type2"] * (len(df) // 2)

    custom_data = df.to_dict("records")
    print(f"   Created {len(custom_data)} records with {len(df.columns)-1} features")

    # Configure training request
    print("\n2. Configuring training job...")
    training_request = {
        "job_name": "example_classification_model",
        "problem_type": "classification",
        "data_source": "custom",
        "target_column": "target",
        "custom_data": custom_data,
        "categorical_columns": ["category_A", "category_B"],
        "test_size": 0.2,
        "validation_size": 0.2,
        "cv_folds": 3,
        "max_trials": 10,  # Reduced for faster demo
        "models_to_try": ["random_forest", "xgboost", "lightgbm"],
        "handle_imbalance": True,
    }

    # Start training
    print("\n3. Starting training job...")
    response = requests.post(f"{API_URL}/train", json=training_request)

    if response.status_code != 200:
        print(f"   ✗ Error: {response.text}")
        return

    result = response.json()
    print(f"   ✓ Job queued: {result['message']}")

    # Wait a bit for job to initialize
    time.sleep(3)

    # Get all jobs to find the actual job_id
    print("\n4. Monitoring training progress...")
    jobs_response = requests.get(f"{API_URL}/jobs")
    jobs = jobs_response.json()

    if not jobs:
        print("   ✗ No jobs found")
        return

    # Get the latest job
    latest_job = jobs[-1]
    job_id = latest_job["job_id"]
    print(f"   Job ID: {job_id}")

    # Monitor progress
    last_progress = -1
    while True:
        response = requests.get(f"{API_URL}/jobs/{job_id}")

        if response.status_code != 200:
            print(f"   ✗ Error getting job status: {response.text}")
            break

        status = response.json()

        # Only print if progress changed
        if status["progress"] != last_progress:
            print(
                f"   [{status['status']}] {status['progress']:.0f}% - {status['current_step']}"
            )
            last_progress = status["progress"]

        if status["status"] == "completed":
            print(f"\n   ✓ Training completed!")
            print(f"   Best Model: {status['best_model']}")
            print(f"   Best Score: {status['best_score']:.4f}")
            break
        elif status["status"] == "failed":
            print(f"\n   ✗ Training failed: {status.get('error_message')}")
            break

        time.sleep(5)

    # Get model information
    print("\n5. Getting model information...")
    response = requests.get(f"{API_URL}/models/{job_id}")

    if response.status_code == 200:
        model_info = response.json()
        print(f"   Model ID: {model_info['model_id']}")
        print(f"   Algorithm: {model_info['algorithm']}")
        print(f"   Problem Type: {model_info['problem_type']}")
        print(f"   Metrics:")
        for metric, value in model_info["metrics"].items():
            print(f"      {metric}: {value:.4f}")
    else:
        print(f"   ✗ Could not get model info")

    # Get feature importance
    print("\n6. Getting feature importance...")
    response = requests.get(f"{API_URL}/models/{job_id}/feature-importance")

    if response.status_code == 200:
        importance = response.json()
        print("   Top 5 Most Important Features:")
        for i, (feature, score) in enumerate(list(importance.items())[:5], 1):
            print(f"      {i}. {feature}: {score:.4f}")

    # Make predictions
    print("\n7. Making predictions on test samples...")
    test_samples = custom_data[:3]
    for sample in test_samples:
        del sample["target"]  # Remove target

    prediction_request = {"model_id": job_id, "data": test_samples}

    response = requests.post(f"{API_URL}/predict", json=prediction_request)

    if response.status_code == 200:
        predictions = response.json()
        print(f"   ✓ Made {len(predictions['predictions'])} predictions")
        print(f"   Predictions: {predictions['predictions']}")
        if predictions.get("probabilities"):
            print(f"   Probabilities: {predictions['probabilities']}")
        print(f"   Prediction time: {predictions['prediction_time']:.3f}s")

    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)
    print(f"\nModel ID: {job_id}")
    print("You can use this model ID to make more predictions.")


if __name__ == "__main__":
    main()
