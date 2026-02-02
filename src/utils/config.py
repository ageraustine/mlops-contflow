"""
Configuration utilities for loading and validating pipeline config.
"""
import yaml
import os
from pathlib import Path
from typing import Dict, Any
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/pipeline_config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)

    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded configuration from {config_path}")
    return config


def load_environment() -> None:
    """Load environment variables from .env file."""
    env_file = Path(".env")

    if env_file.exists():
        load_dotenv(env_file)
        logger.info("Loaded environment variables from .env")
    else:
        logger.warning(".env file not found, using system environment variables")


def get_env_or_default(key: str, default: Any = None) -> Any:
    """
    Get environment variable with fallback to default.

    Args:
        key: Environment variable name
        default: Default value if not found

    Returns:
        Environment variable value or default
    """
    value = os.getenv(key, default)
    if value is None:
        logger.warning(f"Environment variable {key} not set, using default: {default}")
    return value


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration structure and required fields.

    Args:
        config: Configuration dictionary

    Returns:
        True if valid, raises ValueError otherwise
    """
    required_sections = ["kafka", "flink", "iceberg", "training", "mlflow"]

    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")

    # Validate Kafka config
    kafka_config = config.get("kafka", {})
    if not kafka_config.get("bootstrap_servers"):
        raise ValueError("Kafka bootstrap_servers not configured")

    # Validate training config
    training_config = config.get("training", {})
    if not training_config.get("model", {}).get("name"):
        raise ValueError("Training model name not configured")

    logger.info("Configuration validation passed")
    return True


def merge_env_with_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge environment variables into configuration.
    Environment variables take precedence over config file.

    Args:
        config: Base configuration dictionary

    Returns:
        Merged configuration
    """
    # Override Kafka settings from env
    if os.getenv("KAFKA_BOOTSTRAP_SERVERS"):
        config["kafka"]["bootstrap_servers"] = os.getenv("KAFKA_BOOTSTRAP_SERVERS")

    # Override Iceberg settings from env
    if os.getenv("ICEBERG_WAREHOUSE_PATH"):
        config["iceberg"]["warehouse_path"] = os.getenv("ICEBERG_WAREHOUSE_PATH")

    # Override MLflow settings from env
    if os.getenv("MLFLOW_TRACKING_URI"):
        config["mlflow"]["tracking_uri"] = os.getenv("MLFLOW_TRACKING_URI")

    # Override HuggingFace cache
    if os.getenv("HF_HOME"):
        config["training"]["model"]["cache_dir"] = os.getenv("HF_HOME")

    logger.info("Merged environment variables into configuration")
    return config


def get_full_config(config_path: str = "config/pipeline_config.yaml") -> Dict[str, Any]:
    """
    Load, validate, and merge configuration with environment variables.

    Args:
        config_path: Path to configuration file

    Returns:
        Full configuration dictionary
    """
    load_environment()
    config = load_config(config_path)
    config = merge_env_with_config(config)
    validate_config(config)

    return config
