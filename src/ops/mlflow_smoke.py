"""Creates a synthetic setup-verification run, not a model result."""

import os


def main() -> None:
    import mlflow

    uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("00-mlops-setup-check")
    with mlflow.start_run(run_name="setup-smoke-test"):
        mlflow.set_tags({"project": "image-colorization", "stage": "initialization"})
        mlflow.log_param("purpose", "verify MLflow installation")
        mlflow.log_metric("setup_test_passed", 1)
    print(f"MLflow smoke test logged to {uri}")


if __name__ == "__main__":
    main()
