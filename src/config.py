"""
Central configuration loaded from environment variables.
All modules import from here — no scattered os.getenv() calls.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # AWS
    aws_region: str = "ap-south-1"
    aws_account_id: str = ""

    # S3
    data_bucket: str = ""
    artifacts_bucket: str = ""
    models_bucket: str = ""

    # Step Functions
    pipeline_arn: str = ""

    # SageMaker
    sagemaker_role_arn: str = ""
    training_instance_type: str = "ml.m5.large"
    processing_instance_type: str = "ml.t3.medium"
    endpoint_instance_type: str = "ml.t2.medium"
    endpoint_name: str = "aiops-anomaly-detector"
    ecr_image_uri: str = ""

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "aiops-anomaly-detection"

    # Monitoring
    slack_webhook_url: str = ""
    sns_topic_arn: str = ""

    # Quality gate
    f1_threshold: float = 0.80

    # Prometheus
    prometheus_url: str = "http://localhost:9090"


settings = Settings()
