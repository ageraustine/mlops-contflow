"""
Airflow DAG for weekly LLM training pipeline.
Orchestrates data extraction, preprocessing, training, and deployment.
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.providers.apache.flink.operators.flink import FlinkSubmitOperator
from airflow.sensors.external_task import ExternalTaskSensor
from airflow.utils.task_group import TaskGroup
import logging

logger = logging.getLogger(__name__)


# Default arguments for the DAG
default_args = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "email": ["alerts@example.com"],
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


def check_data_availability(**context):
    """Check if new training data is available."""
    from src.flink.iceberg_reader import IcebergDataReader
    import yaml

    with open("/opt/airflow/config/pipeline_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    iceberg_config = config["iceberg"]

    reader = IcebergDataReader(
        catalog_name=iceberg_config["catalog_name"],
        warehouse_path=iceberg_config["warehouse_path"],
        namespace=iceberg_config["namespace"],
        table_name=iceberg_config["tables"]["processed_data"]
    )

    stats = reader.get_statistics()
    logger.info(f"Data statistics: {stats}")

    # Check if there's enough data
    # You can implement custom logic here
    # For now, we'll assume data is always available
    return True


def validate_data_quality(**context):
    """Validate data quality before training."""
    from src.flink.iceberg_reader import IcebergDataReader
    import yaml

    with open("/opt/airflow/config/pipeline_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    iceberg_config = config["iceberg"]
    quality_config = config["data_quality"]

    reader = IcebergDataReader(
        catalog_name=iceberg_config["catalog_name"],
        warehouse_path=iceberg_config["warehouse_path"],
        namespace=iceberg_config["namespace"],
        table_name=iceberg_config["tables"]["processed_data"]
    )

    # Read sample data
    df = reader.read_snapshot(limit=1000)

    # Validate
    issues = []

    # Check text length
    min_length = quality_config.get("min_text_length", 10)
    max_length = quality_config.get("max_text_length", 2048)

    short_texts = (df["text"].str.len() < min_length).sum()
    long_texts = (df["text"].str.len() > max_length).sum()

    if short_texts > len(df) * 0.1:  # More than 10% are too short
        issues.append(f"Too many short texts: {short_texts}/{len(df)}")

    if long_texts > len(df) * 0.1:  # More than 10% are too long
        issues.append(f"Too many long texts: {long_texts}/{len(df)}")

    # Check for null values
    null_texts = df["text"].isna().sum()
    if null_texts > 0:
        issues.append(f"Found {null_texts} null text values")

    if issues:
        logger.warning(f"Data quality issues: {issues}")
        # You can decide whether to fail or continue
        # raise ValueError(f"Data quality check failed: {issues}")
    else:
        logger.info("Data quality check passed")

    return True


def prepare_training_data(**context):
    """Prepare and export training data from Iceberg."""
    from src.flink.iceberg_reader import create_training_dataset
    import yaml

    with open("/opt/airflow/config/pipeline_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    iceberg_config = config["iceberg"]

    logger.info("Exporting training data from Iceberg...")

    train_df, val_df = create_training_dataset(
        catalog_name=iceberg_config["catalog_name"],
        warehouse_path=iceberg_config["warehouse_path"],
        namespace=iceberg_config["namespace"],
        table_name=iceberg_config["tables"]["processed_data"],
        output_path="/opt/airflow/data/processed",
        train_split=0.9
    )

    logger.info(f"Data prepared: train={len(train_df)}, val={len(val_df)}")

    # Push metadata to XCom
    context["ti"].xcom_push(key="train_samples", value=len(train_df))
    context["ti"].xcom_push(key="val_samples", value=len(val_df))


def run_model_training(**context):
    """Run the model training pipeline."""
    from src.training.train_pipeline import run_training_pipeline

    logger.info("Starting model training...")

    model_path = run_training_pipeline(
        config_path="/opt/airflow/config/pipeline_config.yaml"
    )

    logger.info(f"Training complete. Model saved to: {model_path}")

    # Push model path to XCom
    context["ti"].xcom_push(key="model_path", value=model_path)

    return model_path


def evaluate_model(**context):
    """Evaluate the trained model."""
    import yaml
    from src.training.model import LLMFineTuner

    # Pull model path from XCom
    model_path = context["ti"].xcom_pull(
        task_ids="training_group.train_model",
        key="model_path"
    )

    logger.info(f"Evaluating model: {model_path}")

    # Load config
    with open("/opt/airflow/config/pipeline_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Load model and run evaluation
    # This is a placeholder - implement actual evaluation logic
    model = LLMFineTuner(
        model_name=config["training"]["model"]["name"],
        peft_config=config["training"]["peft"],
        learning_rate=1e-4
    )

    # Test inference
    test_prompt = "Translate English to French: Hello"
    response = model.generate(test_prompt, max_length=50)

    logger.info(f"Test response: {response}")

    # Push evaluation metrics to XCom
    context["ti"].xcom_push(key="evaluation_passed", value=True)

    return True


def deploy_model(**context):
    """Deploy the trained model."""
    model_path = context["ti"].xcom_pull(
        task_ids="training_group.train_model",
        key="model_path"
    )

    logger.info(f"Deploying model from: {model_path}")

    # Implement deployment logic here
    # Examples:
    # - Copy to production model registry
    # - Update model serving endpoint
    # - Create model version in MLflow
    # - Deploy to Kubernetes

    # Placeholder
    logger.info("Model deployment complete")

    return True


def send_notification(**context):
    """Send notification about training completion."""
    import json

    model_path = context["ti"].xcom_pull(
        task_ids="training_group.train_model",
        key="model_path"
    )

    train_samples = context["ti"].xcom_pull(
        task_ids="data_group.prepare_data",
        key="train_samples"
    )

    val_samples = context["ti"].xcom_pull(
        task_ids="data_group.prepare_data",
        key="val_samples"
    )

    message = {
        "status": "success",
        "model_path": model_path,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "timestamp": datetime.now().isoformat()
    }

    logger.info(f"Training pipeline completed: {json.dumps(message, indent=2)}")

    # Implement actual notification (Slack, email, etc.)
    # Example: send_slack_message(message)

    return message


# Create the DAG
with DAG(
    "weekly_llm_training",
    default_args=default_args,
    description="Weekly LLM training pipeline with Kafka, Flink, and Iceberg",
    schedule_interval="0 0 * * 0",  # Every Sunday at midnight
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["llm", "training", "weekly", "mlops"],
) as dag:

    # Task: Check if Flink job is running
    check_flink_job = BashOperator(
        task_id="check_flink_preprocessing",
        bash_command="""
        # Check if Flink preprocessing job is running
        # This is a placeholder - adjust based on your Flink setup
        echo "Checking Flink job status..."
        # flink list -r | grep "preprocessing"
        """,
    )

    # Task Group: Data Preparation
    with TaskGroup("data_group", tooltip="Data extraction and validation") as data_group:

        check_data = PythonOperator(
            task_id="check_data_availability",
            python_callable=check_data_availability,
            provide_context=True,
        )

        validate_quality = PythonOperator(
            task_id="validate_data_quality",
            python_callable=validate_data_quality,
            provide_context=True,
        )

        prepare_data = PythonOperator(
            task_id="prepare_data",
            python_callable=prepare_training_data,
            provide_context=True,
        )

        check_data >> validate_quality >> prepare_data

    # Task Group: Model Training
    with TaskGroup("training_group", tooltip="Model training and evaluation") as training_group:

        train_model = PythonOperator(
            task_id="train_model",
            python_callable=run_model_training,
            provide_context=True,
            execution_timeout=timedelta(hours=24),  # Allow up to 24 hours for training
        )

        evaluate = PythonOperator(
            task_id="evaluate_model",
            python_callable=evaluate_model,
            provide_context=True,
        )

        train_model >> evaluate

    # Task: Deploy model
    deploy = PythonOperator(
        task_id="deploy_model",
        python_callable=deploy_model,
        provide_context=True,
    )

    # Task: Send notification
    notify = PythonOperator(
        task_id="send_notification",
        python_callable=send_notification,
        provide_context=True,
        trigger_rule="all_done",  # Run even if some tasks failed
    )

    # Define task dependencies
    check_flink_job >> data_group >> training_group >> deploy >> notify


# Example: Create a separate DAG for monitoring data ingestion
with DAG(
    "monitor_data_ingestion",
    default_args=default_args,
    description="Monitor Kafka and Flink data pipeline",
    schedule_interval="*/30 * * * *",  # Every 30 minutes
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["monitoring", "kafka", "flink"],
) as monitoring_dag:

    check_kafka_lag = BashOperator(
        task_id="check_kafka_consumer_lag",
        bash_command="""
        # Check Kafka consumer lag
        kafka-consumer-groups.sh --bootstrap-server localhost:9092 \
            --group flink-preprocessing --describe
        """,
    )

    check_iceberg_growth = PythonOperator(
        task_id="check_iceberg_table_growth",
        python_callable=check_data_availability,
        provide_context=True,
    )

    check_kafka_lag >> check_iceberg_growth
