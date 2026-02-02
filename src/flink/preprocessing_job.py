"""
Apache Flink job for real-time data preprocessing.
Reads from Kafka, cleans/validates data, and writes to Iceberg tables.
"""
import json
import re
from typing import Dict, Optional
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import (
    KafkaSource,
    KafkaOffsetsInitializer,
    KafkaSink,
    KafkaRecordSerializationSchema
)
from pyflink.common import WatermarkStrategy, SimpleStringSchema
from pyflink.common.serialization import SimpleStringSchema
from pyflink.common.typeinfo import Types
from pyflink.datastream.functions import MapFunction, FilterFunction
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataValidator(FilterFunction):
    """Validates incoming training data."""

    def __init__(self, min_length: int = 10, max_length: int = 2048):
        self.min_length = min_length
        self.max_length = max_length

    def filter(self, value: str) -> bool:
        """Filter out invalid samples."""
        try:
            data = json.loads(value)
            text = data.get("text", "")
            label = data.get("label", "")

            # Check text length
            if len(text) < self.min_length or len(text) > self.max_length:
                return False

            # Check if text is not empty
            if not text.strip():
                return False

            # Basic quality checks
            if text.count(" ") < 2:  # At least a few words
                return False

            return True
        except Exception as e:
            logger.warning(f"Validation error: {e}")
            return False


class DataCleaner(MapFunction):
    """Cleans and preprocesses training data."""

    def map(self, value: str) -> str:
        """Clean and preprocess data."""
        try:
            data = json.loads(value)

            # Clean text
            text = data.get("text", "")
            text = self._clean_text(text)
            data["text"] = text

            # Clean label if present
            if "label" in data and data["label"]:
                data["label"] = self._clean_text(data["label"])

            # Add processing metadata
            data["processed"] = True
            data["cleaning_applied"] = ["whitespace", "special_chars"]

            return json.dumps(data)
        except Exception as e:
            logger.error(f"Cleaning error: {e}")
            return value

    def _clean_text(self, text: str) -> str:
        """Apply text cleaning operations."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove special control characters
        text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text


class IcebergWriter(MapFunction):
    """Prepares data for Iceberg table format."""

    def map(self, value: str) -> str:
        """Transform to Iceberg-compatible format."""
        try:
            data = json.loads(value)

            # Add partitioning keys for Iceberg
            from datetime import datetime
            timestamp = datetime.fromisoformat(data.get("timestamp", datetime.utcnow().isoformat()))

            data["year"] = timestamp.year
            data["month"] = timestamp.month
            data["day"] = timestamp.day

            return json.dumps(data)
        except Exception as e:
            logger.error(f"Iceberg formatting error: {e}")
            return value


def create_flink_job(
    kafka_bootstrap_servers: str,
    source_topic: str,
    sink_topic: str,
    checkpoint_dir: str,
    min_length: int = 10,
    max_length: int = 2048
):
    """
    Create and configure Flink streaming job.

    Args:
        kafka_bootstrap_servers: Kafka broker addresses
        source_topic: Input Kafka topic
        sink_topic: Output Kafka topic
        checkpoint_dir: Directory for checkpoints
        min_length: Minimum text length
        max_length: Maximum text length
    """
    # Create execution environment
    env = StreamExecutionEnvironment.get_execution_environment()

    # Configure checkpointing for fault tolerance
    env.enable_checkpointing(60000)  # Checkpoint every 60 seconds
    env.get_checkpoint_config().set_checkpoint_storage_dir(checkpoint_dir)

    # Set parallelism
    env.set_parallelism(2)

    # Add Kafka connector JAR dependencies
    env.add_jars(
        "file:///path/to/flink-sql-connector-kafka.jar",
        "file:///path/to/iceberg-flink-runtime.jar"
    )

    # Configure Kafka source
    kafka_source = KafkaSource.builder() \
        .set_bootstrap_servers(kafka_bootstrap_servers) \
        .set_topics(source_topic) \
        .set_group_id("flink-preprocessing") \
        .set_starting_offsets(KafkaOffsetsInitializer.earliest()) \
        .set_value_only_deserializer(SimpleStringSchema()) \
        .build()

    # Create data stream
    data_stream = env.from_source(
        kafka_source,
        WatermarkStrategy.no_watermarks(),
        "Kafka Source"
    )

    # Apply transformations
    processed_stream = data_stream \
        .filter(DataValidator(min_length, max_length)) \
        .map(DataCleaner()) \
        .map(IcebergWriter())

    # Configure Kafka sink
    kafka_sink = KafkaSink.builder() \
        .set_bootstrap_servers(kafka_bootstrap_servers) \
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic(sink_topic)
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        ) \
        .build()

    # Add sink
    processed_stream.sink_to(kafka_sink)

    # Execute job
    env.execute("Training Data Preprocessing Job")


def create_flink_sql_job(
    kafka_bootstrap_servers: str,
    source_topic: str,
    iceberg_catalog: str,
    iceberg_warehouse: str,
    iceberg_database: str,
    iceberg_table: str
):
    """
    Alternative: Create Flink SQL job for Iceberg integration.
    This provides better Iceberg integration using Flink SQL.

    Args:
        kafka_bootstrap_servers: Kafka broker addresses
        source_topic: Input Kafka topic
        iceberg_catalog: Iceberg catalog name
        iceberg_warehouse: Iceberg warehouse path
        iceberg_database: Iceberg database/namespace
        iceberg_table: Iceberg table name
    """
    from pyflink.table import EnvironmentSettings, TableEnvironment

    # Create Table Environment
    env_settings = EnvironmentSettings.in_streaming_mode()
    table_env = TableEnvironment.create(env_settings)

    # Set checkpoint interval
    table_env.get_config().get_configuration().set_string(
        "execution.checkpointing.interval", "60s"
    )

    # Create Kafka source table
    kafka_ddl = f"""
        CREATE TABLE kafka_source (
            text STRING,
            label STRING,
            metadata MAP<STRING, STRING>,
            timestamp TIMESTAMP(3),
            source STRING,
            WATERMARK FOR timestamp AS timestamp - INTERVAL '5' SECOND
        ) WITH (
            'connector' = 'kafka',
            'topic' = '{source_topic}',
            'properties.bootstrap.servers' = '{kafka_bootstrap_servers}',
            'properties.group.id' = 'flink-sql-consumer',
            'scan.startup.mode' = 'earliest-offset',
            'format' = 'json',
            'json.fail-on-missing-field' = 'false',
            'json.ignore-parse-errors' = 'true'
        )
    """

    table_env.execute_sql(kafka_ddl)

    # Create Iceberg catalog
    catalog_ddl = f"""
        CREATE CATALOG {iceberg_catalog} WITH (
            'type' = 'iceberg',
            'catalog-type' = 'hadoop',
            'warehouse' = '{iceberg_warehouse}',
            'property-version' = '1'
        )
    """

    table_env.execute_sql(catalog_ddl)

    # Use Iceberg catalog
    table_env.use_catalog(iceberg_catalog)

    # Create database if not exists
    table_env.execute_sql(f"CREATE DATABASE IF NOT EXISTS {iceberg_database}")
    table_env.use_database(iceberg_database)

    # Create Iceberg sink table
    iceberg_ddl = f"""
        CREATE TABLE IF NOT EXISTS {iceberg_table} (
            text STRING,
            label STRING,
            metadata MAP<STRING, STRING>,
            timestamp TIMESTAMP(3),
            source STRING,
            year INT,
            month INT,
            day INT,
            processed BOOLEAN
        ) PARTITIONED BY (year, month, day)
        WITH (
            'write.format.default' = 'parquet',
            'write.target-file-size-bytes' = '134217728',
            'write.metadata.compression-codec' = 'gzip'
        )
    """

    table_env.execute_sql(iceberg_ddl)

    # Insert data from Kafka to Iceberg with transformations
    insert_sql = f"""
        INSERT INTO {iceberg_table}
        SELECT
            TRIM(text) as text,
            TRIM(label) as label,
            metadata,
            timestamp,
            source,
            YEAR(timestamp) as year,
            MONTH(timestamp) as month,
            DAYOFMONTH(timestamp) as day,
            TRUE as processed
        FROM default_catalog.default_database.kafka_source
        WHERE
            CHAR_LENGTH(text) >= 10
            AND CHAR_LENGTH(text) <= 2048
            AND text IS NOT NULL
            AND TRIM(text) <> ''
    """

    # Execute the streaming SQL job
    table_result = table_env.execute_sql(insert_sql)

    logger.info("Flink SQL job started")
    return table_result


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Flink Preprocessing Job")
    parser.add_argument(
        "--config",
        default="config/pipeline_config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--mode",
        choices=["datastream", "sql"],
        default="sql",
        help="Flink API mode (datastream or sql)"
    )

    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    kafka_config = config['kafka']
    iceberg_config = config['iceberg']
    flink_config = config['flink']
    quality_config = config.get('data_quality', {})

    if args.mode == "sql":
        logger.info("Starting Flink SQL job...")
        create_flink_sql_job(
            kafka_bootstrap_servers=kafka_config['bootstrap_servers'],
            source_topic=kafka_config['topics']['raw_data'],
            iceberg_catalog=iceberg_config['catalog_name'],
            iceberg_warehouse=iceberg_config['warehouse_path'],
            iceberg_database=iceberg_config['namespace'],
            iceberg_table=iceberg_config['tables']['processed_data']
        )
    else:
        logger.info("Starting Flink DataStream job...")
        create_flink_job(
            kafka_bootstrap_servers=kafka_config['bootstrap_servers'],
            source_topic=kafka_config['topics']['raw_data'],
            sink_topic=kafka_config['topics']['processed_data'],
            checkpoint_dir=flink_config['checkpoint_dir'],
            min_length=quality_config.get('min_text_length', 10),
            max_length=quality_config.get('max_text_length', 2048)
        )
