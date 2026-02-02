"""Kafka module for data ingestion and streaming."""
from .producer import TrainingDataProducer, simulate_data_stream
from .consumer import TrainingDataConsumer

__all__ = ["TrainingDataProducer", "TrainingDataConsumer", "simulate_data_stream"]
