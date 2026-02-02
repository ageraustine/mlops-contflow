"""
Kafka Consumer for reading processed training data.
Can be used for monitoring or direct consumption by training pipeline.
"""
import json
from typing import Callable, Optional
from kafka import KafkaConsumer
from kafka.errors import KafkaError
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingDataConsumer:
    """Consumes processed training data from Kafka."""

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str,
        auto_offset_reset: str = "earliest"
    ):
        """
        Initialize Kafka consumer.

        Args:
            bootstrap_servers: Kafka broker addresses
            topic: Topic to consume from
            group_id: Consumer group ID
            auto_offset_reset: Where to start reading (earliest/latest)
        """
        self.topic = topic
        self.consumer = KafkaConsumer(
            topic,
            bootstrap_servers=bootstrap_servers,
            group_id=group_id,
            auto_offset_reset=auto_offset_reset,
            enable_auto_commit=True,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            key_deserializer=lambda k: k.decode('utf-8') if k else None
        )
        logger.info(f"Kafka consumer initialized for topic: {topic}")

    def consume_messages(
        self,
        callback: Callable[[dict], None],
        max_messages: Optional[int] = None
    ):
        """
        Consume messages and process them with callback.

        Args:
            callback: Function to process each message
            max_messages: Maximum number of messages to consume (None = infinite)
        """
        count = 0
        try:
            for message in self.consumer:
                callback(message.value)
                count += 1

                if max_messages and count >= max_messages:
                    break

                if count % 100 == 0:
                    logger.info(f"Consumed {count} messages")

        except KeyboardInterrupt:
            logger.info("Consumer interrupted by user")
        except Exception as e:
            logger.error(f"Error consuming messages: {e}")
            raise
        finally:
            self.close()

    def close(self):
        """Close the consumer."""
        self.consumer.close()
        logger.info("Consumer closed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Kafka Training Data Consumer")
    parser.add_argument(
        "--bootstrap-servers",
        default="localhost:9092",
        help="Kafka bootstrap servers"
    )
    parser.add_argument(
        "--topic",
        default="training-data-processed",
        help="Kafka topic"
    )
    parser.add_argument(
        "--group-id",
        default="llm-training-consumer",
        help="Consumer group ID"
    )
    parser.add_argument(
        "--max-messages",
        type=int,
        default=None,
        help="Maximum messages to consume"
    )

    args = parser.parse_args()

    def print_message(msg):
        print(f"Received: {json.dumps(msg, indent=2)}")

    consumer = TrainingDataConsumer(
        args.bootstrap_servers,
        args.topic,
        args.group_id
    )

    logger.info("Starting to consume messages...")
    consumer.consume_messages(print_message, args.max_messages)
