"""
Kafka Producer for streaming training data to the pipeline.
Simulates incoming training data from various sources.
"""
import json
import time
from typing import Dict, List, Optional
from datetime import datetime
from kafka import KafkaProducer
from kafka.errors import KafkaError
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingDataProducer:
    """Produces training data to Kafka topic."""

    def __init__(self, bootstrap_servers: str, topic: str):
        """
        Initialize Kafka producer.

        Args:
            bootstrap_servers: Kafka broker addresses
            topic: Topic to produce messages to
        """
        self.topic = topic
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if k else None,
            acks='all',
            retries=3,
            max_in_flight_requests_per_connection=1
        )
        logger.info(f"Kafka producer initialized for topic: {topic}")

    def send_training_sample(
        self,
        text: str,
        label: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """
        Send a single training sample to Kafka.

        Args:
            text: Input text for training
            label: Optional label/target text
            metadata: Additional metadata
        """
        message = {
            "text": text,
            "label": label,
            "metadata": metadata or {},
            "timestamp": datetime.utcnow().isoformat(),
            "source": metadata.get("source", "unknown") if metadata else "unknown"
        }

        try:
            future = self.producer.send(
                self.topic,
                key=str(hash(text)),
                value=message
            )
            future.get(timeout=10)
            logger.debug(f"Sent message to {self.topic}")
        except KafkaError as e:
            logger.error(f"Failed to send message: {e}")
            raise

    def send_batch(self, samples: List[Dict]) -> None:
        """
        Send a batch of training samples.

        Args:
            samples: List of training samples with 'text' and optional 'label'
        """
        for sample in samples:
            self.send_training_sample(
                text=sample.get("text", ""),
                label=sample.get("label"),
                metadata=sample.get("metadata", {})
            )

        self.producer.flush()
        logger.info(f"Sent batch of {len(samples)} samples to {self.topic}")

    def close(self):
        """Close the producer and flush remaining messages."""
        self.producer.flush()
        self.producer.close()
        logger.info("Producer closed")


def simulate_data_stream(
    bootstrap_servers: str,
    topic: str,
    num_samples: int = 100,
    delay: float = 0.1
):
    """
    Simulate streaming training data for testing.

    Args:
        bootstrap_servers: Kafka broker addresses
        topic: Topic to produce to
        num_samples: Number of samples to generate
        delay: Delay between messages in seconds
    """
    producer = TrainingDataProducer(bootstrap_servers, topic)

    # Example training data (instruction-response pairs)
    sample_data = [
        {
            "text": "Translate English to French: Hello, how are you?",
            "label": "Bonjour, comment allez-vous?",
            "metadata": {"task": "translation", "language_pair": "en-fr"}
        },
        {
            "text": "Summarize: Machine learning is a subset of artificial intelligence...",
            "label": "ML is an AI subset enabling computers to learn from data.",
            "metadata": {"task": "summarization", "domain": "tech"}
        },
        {
            "text": "Answer the question: What is the capital of France?",
            "label": "The capital of France is Paris.",
            "metadata": {"task": "qa", "category": "geography"}
        },
        {
            "text": "Classify sentiment: This movie was absolutely fantastic!",
            "label": "positive",
            "metadata": {"task": "sentiment", "domain": "movies"}
        },
        {
            "text": "Generate code: Write a Python function to calculate fibonacci numbers",
            "label": "def fib(n):\n    if n <= 1: return n\n    return fib(n-1) + fib(n-2)",
            "metadata": {"task": "code_generation", "language": "python"}
        }
    ]

    try:
        for i in range(num_samples):
            sample = sample_data[i % len(sample_data)].copy()
            sample["metadata"]["sample_id"] = i
            producer.send_training_sample(
                text=sample["text"],
                label=sample["label"],
                metadata=sample["metadata"]
            )

            if (i + 1) % 10 == 0:
                logger.info(f"Produced {i + 1} samples")

            time.sleep(delay)

    finally:
        producer.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Kafka Training Data Producer")
    parser.add_argument(
        "--bootstrap-servers",
        default="localhost:9092",
        help="Kafka bootstrap servers"
    )
    parser.add_argument(
        "--topic",
        default="training-data-raw",
        help="Kafka topic"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to produce"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between messages (seconds)"
    )

    args = parser.parse_args()

    logger.info("Starting data stream simulation...")
    simulate_data_stream(
        args.bootstrap_servers,
        args.topic,
        args.num_samples,
        args.delay
    )
