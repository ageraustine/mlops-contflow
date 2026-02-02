"""
Main training pipeline that orchestrates data loading and model training.
"""
import yaml
import logging
from pathlib import Path
from datetime import datetime
import mlflow

from src.flink.iceberg_reader import create_training_dataset
from src.training.dataset import create_dataloaders
from src.training.model import LLMTrainer, LLMFineTuner

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_training_pipeline(config_path: str = "config/pipeline_config.yaml"):
    """
    Run the complete training pipeline.

    Args:
        config_path: Path to configuration file

    Returns:
        Path to trained model
    """
    # Load configuration
    logger.info(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Set MLflow tracking
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # Start MLflow run
    with mlflow.start_run(run_name=f"weekly_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Log configuration
        mlflow.log_params({
            "model_name": config["training"]["model"]["name"],
            "peft_method": config["training"]["peft"]["method"],
            "learning_rate": config["training"]["optimizer"]["learning_rate"],
            "batch_size": config["training"]["dataloader"]["batch_size"],
            "max_epochs": config["training"]["lightning"]["max_epochs"]
        })

        # Step 1: Extract data from Iceberg
        logger.info("=" * 80)
        logger.info("STEP 1: Extracting training data from Iceberg")
        logger.info("=" * 80)

        iceberg_config = config["iceberg"]
        data_output_path = Path("./data/processed")
        data_output_path.mkdir(parents=True, exist_ok=True)

        train_df, val_df = create_training_dataset(
            catalog_name=iceberg_config["catalog_name"],
            warehouse_path=iceberg_config["warehouse_path"],
            namespace=iceberg_config["namespace"],
            table_name=iceberg_config["tables"]["processed_data"],
            output_path=str(data_output_path),
            train_split=0.9
        )

        mlflow.log_metrics({
            "train_samples": len(train_df),
            "val_samples": len(val_df)
        })

        # Step 2: Create dataloaders
        logger.info("=" * 80)
        logger.info("STEP 2: Creating dataloaders")
        logger.info("=" * 80)

        trainer = LLMTrainer(config)
        trainer.setup_model()

        dataloader_config = config["training"]["dataloader"]

        train_loader, val_loader = create_dataloaders(
            train_path=str(data_output_path / "train.parquet"),
            val_path=str(data_output_path / "val.parquet"),
            tokenizer=trainer.model.tokenizer,
            batch_size=dataloader_config["batch_size"],
            max_length=dataloader_config["max_length"],
            num_workers=dataloader_config["num_workers"]
        )

        # Step 3: Train model
        logger.info("=" * 80)
        logger.info("STEP 3: Training model")
        logger.info("=" * 80)

        model_path = trainer.train(train_loader, val_loader)

        # Step 4: Log model to MLflow
        logger.info("=" * 80)
        logger.info("STEP 4: Logging model to MLflow")
        logger.info("=" * 80)

        mlflow.log_artifacts(model_path, "model")

        logger.info("=" * 80)
        logger.info("TRAINING PIPELINE COMPLETE")
        logger.info(f"Model saved to: {model_path}")
        logger.info("=" * 80)

        return model_path


def test_inference(model_path: str, config_path: str = "config/pipeline_config.yaml"):
    """
    Test inference with trained model.

    Args:
        model_path: Path to trained PEFT model
        config_path: Path to configuration file
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load model
    logger.info("Loading model for inference...")
    model = LLMFineTuner(
        model_name=config["training"]["model"]["name"],
        peft_config=config["training"]["peft"],
        learning_rate=1e-4  # Dummy value
    )
    model.load_for_inference(model_path)

    # Test prompts
    test_prompts = [
        "Translate English to French: Hello, how are you?",
        "Summarize: Machine learning is a subset of artificial intelligence...",
        "Answer the question: What is the capital of France?"
    ]

    logger.info("Testing inference...")
    for prompt in test_prompts:
        logger.info(f"\nPrompt: {prompt}")
        response = model.generate(prompt, max_length=128)
        logger.info(f"Response: {response}")


def run_incremental_training(
    base_model_path: str,
    config_path: str = "config/pipeline_config.yaml"
):
    """
    Run incremental training on new data.

    Args:
        base_model_path: Path to previously trained model
        config_path: Configuration file path
    """
    logger.info("Starting incremental training...")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load existing model
    trainer = LLMTrainer(config)
    trainer.setup_model()
    trainer.model.load_for_inference(base_model_path)

    # Load new data (implement incremental data fetch)
    logger.info("Fetching new data since last training...")
    # TODO: Implement incremental data fetching from Iceberg

    # Continue training
    # trainer.train(train_loader, val_loader)

    logger.info("Incremental training complete")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LLM Training Pipeline")
    parser.add_argument(
        "--config",
        default="config/pipeline_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--mode",
        choices=["train", "test", "incremental"],
        default="train",
        help="Mode: train, test, or incremental"
    )
    parser.add_argument(
        "--model-path",
        help="Path to trained model (for test/incremental mode)"
    )

    args = parser.parse_args()

    if args.mode == "train":
        model_path = run_training_pipeline(args.config)
        logger.info(f"Training complete. Model: {model_path}")

    elif args.mode == "test":
        if not args.model_path:
            raise ValueError("--model-path required for test mode")
        test_inference(args.model_path, args.config)

    elif args.mode == "incremental":
        if not args.model_path:
            raise ValueError("--model-path required for incremental mode")
        run_incremental_training(args.model_path, args.config)
