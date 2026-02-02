"""
Metrics tracking and reporting utilities.
"""
import json
import time
from typing import Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class MetricsTracker:
    """Track and report metrics during training and inference."""

    def __init__(self, run_name: Optional[str] = None):
        """
        Initialize metrics tracker.

        Args:
            run_name: Optional run name for organizing metrics
        """
        self.run_name = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.metrics: Dict[str, Any] = {}
        self.start_time = time.time()

    def log_metric(self, name: str, value: Any, step: Optional[int] = None):
        """
        Log a metric value.

        Args:
            name: Metric name
            value: Metric value
            step: Optional step/epoch number
        """
        if name not in self.metrics:
            self.metrics[name] = []

        self.metrics[name].append({
            "value": value,
            "step": step,
            "timestamp": datetime.now().isoformat()
        })

        logger.info(f"Metric logged: {name}={value} (step={step})")

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric name-value pairs
            step: Optional step/epoch number
        """
        for name, value in metrics.items():
            self.log_metric(name, value, step)

    def get_metric(self, name: str) -> list:
        """
        Get all values for a metric.

        Args:
            name: Metric name

        Returns:
            List of metric values with metadata
        """
        return self.metrics.get(name, [])

    def get_latest_metric(self, name: str) -> Optional[Any]:
        """
        Get the latest value for a metric.

        Args:
            name: Metric name

        Returns:
            Latest metric value or None
        """
        values = self.get_metric(name)
        return values[-1]["value"] if values else None

    def compute_summary(self) -> Dict[str, Any]:
        """
        Compute summary statistics for all metrics.

        Returns:
            Dictionary with summary statistics
        """
        summary = {}

        for name, values in self.metrics.items():
            numeric_values = [
                v["value"] for v in values
                if isinstance(v["value"], (int, float))
            ]

            if numeric_values:
                summary[name] = {
                    "count": len(numeric_values),
                    "min": min(numeric_values),
                    "max": max(numeric_values),
                    "mean": sum(numeric_values) / len(numeric_values),
                    "latest": numeric_values[-1]
                }

        return summary

    def save_metrics(self, output_dir: str):
        """
        Save metrics to file.

        Args:
            output_dir: Directory to save metrics
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        metrics_file = output_path / f"metrics_{self.run_name}.json"

        with open(metrics_file, 'w') as f:
            json.dump({
                "run_name": self.run_name,
                "start_time": self.start_time,
                "end_time": time.time(),
                "duration_seconds": time.time() - self.start_time,
                "metrics": self.metrics,
                "summary": self.compute_summary()
            }, f, indent=2)

        logger.info(f"Metrics saved to {metrics_file}")

    def print_summary(self):
        """Print metrics summary to console."""
        summary = self.compute_summary()

        print("\n" + "=" * 80)
        print(f"METRICS SUMMARY - {self.run_name}")
        print("=" * 80)

        for name, stats in summary.items():
            print(f"\n{name}:")
            for stat_name, value in stats.items():
                print(f"  {stat_name}: {value:.4f}" if isinstance(value, float) else f"  {stat_name}: {value}")

        duration = time.time() - self.start_time
        print(f"\nTotal Duration: {duration:.2f} seconds")
        print("=" * 80 + "\n")


def calculate_perplexity(loss: float) -> float:
    """
    Calculate perplexity from loss.

    Args:
        loss: Cross-entropy loss

    Returns:
        Perplexity value
    """
    import math
    return math.exp(loss)


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.

    Args:
        seconds: Duration in seconds

    Returns:
        Formatted string (e.g., "2h 15m 30s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    parts = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")

    return " ".join(parts)


def estimate_remaining_time(
    current_step: int,
    total_steps: int,
    elapsed_time: float
) -> str:
    """
    Estimate remaining training time.

    Args:
        current_step: Current training step
        total_steps: Total number of steps
        elapsed_time: Time elapsed so far (seconds)

    Returns:
        Estimated remaining time as string
    """
    if current_step == 0:
        return "N/A"

    time_per_step = elapsed_time / current_step
    remaining_steps = total_steps - current_step
    remaining_seconds = time_per_step * remaining_steps

    return format_duration(remaining_seconds)
