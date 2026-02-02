"""
Iceberg data reader for training pipeline.
Reads processed data from Iceberg tables for model training.
"""
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog import load_catalog
from pyiceberg.table import Table
from typing import Iterator, Dict, Optional, List
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IcebergDataReader:
    """Reads training data from Iceberg tables."""

    def __init__(
        self,
        catalog_name: str,
        warehouse_path: str,
        namespace: str,
        table_name: str
    ):
        """
        Initialize Iceberg reader.

        Args:
            catalog_name: Iceberg catalog name
            warehouse_path: Path to Iceberg warehouse
            namespace: Database/namespace name
            table_name: Table name
        """
        self.catalog = load_catalog(
            catalog_name,
            **{
                "type": "hadoop",
                "warehouse": warehouse_path,
            }
        )
        self.table_identifier = f"{namespace}.{table_name}"
        self.table: Optional[Table] = None

        logger.info(f"Initialized Iceberg reader for {self.table_identifier}")

    def load_table(self) -> Table:
        """Load the Iceberg table."""
        if self.table is None:
            self.table = self.catalog.load_table(self.table_identifier)
            logger.info(f"Loaded table: {self.table_identifier}")
        return self.table

    def read_snapshot(
        self,
        columns: Optional[List[str]] = None,
        filters: Optional[str] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Read data from latest snapshot.

        Args:
            columns: List of columns to read
            filters: Filter expression (e.g., "year = 2024")
            limit: Maximum number of rows to read

        Returns:
            DataFrame with training data
        """
        table = self.load_table()

        # Build scan
        scan = table.scan()

        if columns:
            scan = scan.select(*columns)

        if filters:
            # Parse and apply filters
            # Example: "year = 2024 AND month = 1"
            scan = scan.filter(filters)

        if limit:
            scan = scan.limit(limit)

        # Read to Arrow table then convert to pandas
        arrow_table = scan.to_arrow()
        df = arrow_table.to_pandas()

        logger.info(f"Read {len(df)} rows from {self.table_identifier}")
        return df

    def read_incremental(
        self,
        start_snapshot_id: Optional[int] = None,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Read incremental data since a snapshot.

        Args:
            start_snapshot_id: Snapshot ID to start from (None = all data)
            columns: Columns to read

        Returns:
            DataFrame with new data
        """
        table = self.load_table()

        if start_snapshot_id:
            # Read changes since snapshot
            scan = table.scan(
                snapshot_id=start_snapshot_id,
                selected_fields=columns or []
            )
        else:
            # Read all data
            scan = table.scan(selected_fields=columns or [])

        arrow_table = scan.to_arrow()
        df = arrow_table.to_pandas()

        logger.info(f"Read {len(df)} incremental rows")
        return df

    def read_time_range(
        self,
        start_date: str,
        end_date: Optional[str] = None,
        columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Read data for a specific time range.

        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD), None = today
            columns: Columns to read

        Returns:
            DataFrame with data in time range
        """
        from datetime import datetime

        start = datetime.strptime(start_date, "%Y-%m-%d")
        start_filter = f"year >= {start.year} AND month >= {start.month} AND day >= {start.day}"

        if end_date:
            end = datetime.strptime(end_date, "%Y-%m-%d")
            start_filter += f" AND year <= {end.year} AND month <= {end.month} AND day <= {end.day}"

        return self.read_snapshot(columns=columns, filters=start_filter)

    def get_statistics(self) -> Dict:
        """Get table statistics."""
        table = self.load_table()

        metadata = table.metadata
        snapshots = metadata.snapshots

        stats = {
            "table_identifier": self.table_identifier,
            "current_snapshot_id": metadata.current_snapshot_id,
            "num_snapshots": len(snapshots),
            "schema": str(table.schema()),
            "partition_spec": str(table.spec()),
        }

        logger.info(f"Table statistics: {stats}")
        return stats

    def iter_batches(
        self,
        batch_size: int = 1000,
        columns: Optional[List[str]] = None,
        filters: Optional[str] = None
    ) -> Iterator[pd.DataFrame]:
        """
        Iterate over data in batches.

        Args:
            batch_size: Number of rows per batch
            columns: Columns to read
            filters: Filter expression

        Yields:
            DataFrame batches
        """
        table = self.load_table()

        scan = table.scan()
        if columns:
            scan = scan.select(*columns)
        if filters:
            scan = scan.filter(filters)

        # Read as Arrow table
        arrow_table = scan.to_arrow()

        # Iterate in batches
        total_rows = arrow_table.num_rows
        for i in range(0, total_rows, batch_size):
            batch = arrow_table.slice(i, min(batch_size, total_rows - i))
            yield batch.to_pandas()


def create_training_dataset(
    catalog_name: str,
    warehouse_path: str,
    namespace: str,
    table_name: str,
    output_path: str,
    train_split: float = 0.9
):
    """
    Create training and validation datasets from Iceberg table.

    Args:
        catalog_name: Iceberg catalog name
        warehouse_path: Warehouse path
        namespace: Database name
        table_name: Table name
        output_path: Path to save datasets
        train_split: Train/validation split ratio
    """
    reader = IcebergDataReader(catalog_name, warehouse_path, namespace, table_name)

    # Read all data
    df = reader.read_snapshot(columns=["text", "label", "metadata"])

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split
    split_idx = int(len(df) * train_split)
    train_df = df[:split_idx]
    val_df = df[split_idx:]

    # Save
    train_df.to_parquet(f"{output_path}/train.parquet", index=False)
    val_df.to_parquet(f"{output_path}/val.parquet", index=False)

    logger.info(f"Created datasets: train={len(train_df)}, val={len(val_df)}")
    logger.info(f"Saved to {output_path}")

    return train_df, val_df


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Iceberg Data Reader")
    parser.add_argument(
        "--config",
        default="config/pipeline_config.yaml",
        help="Configuration file"
    )
    parser.add_argument(
        "--action",
        choices=["stats", "read", "export"],
        default="stats",
        help="Action to perform"
    )
    parser.add_argument(
        "--output",
        default="./data/processed",
        help="Output path for export"
    )

    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    iceberg_config = config['iceberg']

    reader = IcebergDataReader(
        catalog_name=iceberg_config['catalog_name'],
        warehouse_path=iceberg_config['warehouse_path'],
        namespace=iceberg_config['namespace'],
        table_name=iceberg_config['tables']['processed_data']
    )

    if args.action == "stats":
        stats = reader.get_statistics()
        print(f"Table Statistics:\n{stats}")

    elif args.action == "read":
        df = reader.read_snapshot(limit=10)
        print(f"Sample data:\n{df.head()}")

    elif args.action == "export":
        create_training_dataset(
            catalog_name=iceberg_config['catalog_name'],
            warehouse_path=iceberg_config['warehouse_path'],
            namespace=iceberg_config['namespace'],
            table_name=iceberg_config['tables']['processed_data'],
            output_path=args.output
        )
