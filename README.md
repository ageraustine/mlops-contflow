# ContFlow - Continuous LLM Training Pipeline

A production-ready MLOps pipeline for continuous LLM fine-tuning using Apache Kafka, Flink, Iceberg, and PyTorch Lightning with PEFT.

## Architecture

```
Data Sources → Kafka → Flink (Preprocessing) → Iceberg → Airflow → Training (PyTorch Lightning + PEFT) → MLflow → Deployment
```

### Components

1. **Apache Kafka (KRaft)**: Real-time data streaming and ingestion (Zookeeper-free)
2. **Apache Flink**: Stream processing and data quality validation
3. **Apache Iceberg**: Data lake table format with time-travel capabilities
4. **Apache Airflow**: Workflow orchestration (weekly training schedule)
5. **PyTorch Lightning**: Scalable deep learning training
6. **PEFT (LoRA)**: Parameter-efficient fine-tuning
7. **MLflow**: Experiment tracking and model registry
8. **MinIO**: S3-compatible object storage

## Features

- ✅ Real-time data ingestion via Kafka
- ✅ Automated data preprocessing with Flink
- ✅ Data versioning with Iceberg
- ✅ Weekly automated training schedule
- ✅ Parameter-efficient fine-tuning (LoRA, Prefix Tuning, etc.)
- ✅ Experiment tracking with MLflow
- ✅ Data quality validation
- ✅ Incremental training support
- ✅ Model versioning and deployment

## Project Structure

```
contflow/
├── config/
│   └── pipeline_config.yaml       # Main configuration
├── src/
│   ├── kafka/
│   │   ├── producer.py            # Kafka data producer
│   │   └── consumer.py            # Kafka consumer
│   ├── flink/
│   │   ├── preprocessing_job.py   # Flink preprocessing job
│   │   └── iceberg_reader.py      # Iceberg data reader
│   ├── training/
│   │   ├── dataset.py             # PyTorch datasets
│   │   ├── model.py               # PyTorch Lightning model
│   │   └── train_pipeline.py     # Training orchestration
│   └── airflow/
│       └── weekly_training_dag.py # Airflow DAG
├── data/
│   ├── raw/                       # Raw data
│   └── processed/                 # Processed datasets
├── models/                        # Trained models
├── logs/                          # Training logs
├── notebooks/                     # Jupyter notebooks
├── tests/                         # Unit tests
├── docker-compose.yml             # Docker services
├── Dockerfile.airflow             # Airflow container
└── requirements.txt               # Python dependencies
```

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+
- NVIDIA GPU (recommended for training)

### 1. Clone and Setup

```bash
git clone <repository-url>
cd contflow

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start Services

```bash
# Start all services (Kafka, Flink, Airflow, MLflow, etc.)
docker-compose up -d

# Check service status
docker-compose ps
```

### 3. Access Web UIs

- **Kafka UI**: http://localhost:8080
- **Flink Dashboard**: http://localhost:8081
- **Airflow**: http://localhost:8082 (admin/admin)
- **MLflow**: http://localhost:5000
- **MinIO Console**: http://localhost:9001 (minioadmin/minioadmin)

### 4. Run the Pipeline

#### Step 1: Produce Training Data

```bash
# Simulate data stream to Kafka
python -m src.kafka.producer \
    --bootstrap-servers localhost:9092 \
    --topic training-data-raw \
    --num-samples 1000
```

#### Step 2: Start Flink Preprocessing Job

```bash
# Submit Flink job for data preprocessing
python -m src.flink.preprocessing_job \
    --config config/pipeline_config.yaml \
    --mode sql
```

#### Step 3: Verify Data in Iceberg

```bash
# Check Iceberg table statistics
python -m src.flink.iceberg_reader \
    --config config/pipeline_config.yaml \
    --action stats
```

#### Step 4: Run Training

```bash
# Run manual training
python -m src.training.train_pipeline \
    --config config/pipeline_config.yaml \
    --mode train
```

Or let Airflow handle it automatically (weekly schedule).

## Configuration

Edit `config/pipeline_config.yaml` to customize:

### Model Configuration

```yaml
training:
  model:
    name: "meta-llama/Llama-2-7b-hf"  # Or any HuggingFace model

  peft:
    method: "lora"
    lora_r: 8
    lora_alpha: 32
    target_modules: ["q_proj", "v_proj"]
```

### Training Schedule

Default: Every Sunday at midnight (Airflow cron: `0 0 * * 0`)

Change in `src/airflow/weekly_training_dag.py`:
```python
schedule_interval="0 0 * * 0"  # Cron expression
```

## Usage Examples

### 1. Produce Custom Training Data

```python
from src.kafka.producer import TrainingDataProducer

producer = TrainingDataProducer(
    bootstrap_servers="localhost:9092",
    topic="training-data-raw"
)

# Send instruction-response pairs
producer.send_training_sample(
    text="Translate English to French: Hello",
    label="Bonjour",
    metadata={"task": "translation", "source": "custom"}
)
```

### 2. Read from Iceberg

```python
from src.flink.iceberg_reader import IcebergDataReader

reader = IcebergDataReader(
    catalog_name="training_catalog",
    warehouse_path="file:///tmp/iceberg-warehouse",
    namespace="llm_training",
    table_name="processed_training_data"
)

# Read latest data
df = reader.read_snapshot(limit=100)
print(df.head())
```

### 3. Test Model Inference

```python
from src.training.model import LLMFineTuner

model = LLMFineTuner(
    model_name="meta-llama/Llama-2-7b-hf",
    peft_config={"method": "lora", "lora_r": 8}
)

model.load_for_inference("./models/checkpoints/final")

response = model.generate(
    "Translate English to French: Hello",
    max_length=50
)
print(response)
```

## Monitoring

### Kafka Consumer Lag

```bash
docker exec -it kafka kafka-consumer-groups.sh \
    --bootstrap-server localhost:9092 \
    --group flink-preprocessing \
    --describe
```

### Flink Job Status

Visit http://localhost:8081 or:

```bash
docker exec -it flink-jobmanager flink list -r
```

### Training Metrics

View in MLflow UI: http://localhost:5000

## Airflow DAG

The weekly training DAG includes:

1. **Data Group**:
   - Check data availability
   - Validate data quality
   - Prepare training datasets

2. **Training Group**:
   - Train model with PEFT
   - Evaluate model

3. **Deployment**:
   - Deploy trained model
   - Send notifications

## Advanced Features

### Incremental Training

```bash
python -m src.training.train_pipeline \
    --mode incremental \
    --model-path ./models/checkpoints/final
```

### Custom PEFT Methods

Supported methods:
- `lora`: Low-Rank Adaptation
- `prefix_tuning`: Prefix Tuning
- `p_tuning`: P-Tuning
- `prompt_tuning`: Prompt Tuning

Configure in `config/pipeline_config.yaml`.

### Data Quality Rules

Customize in config:

```yaml
data_quality:
  min_text_length: 10
  max_text_length: 2048
  remove_duplicates: true
```

## Production Deployment

### Scale Flink

Increase task managers in `docker-compose.yml`:

```yaml
flink-taskmanager:
  deploy:
    replicas: 4  # Scale horizontally
```

### GPU Support

Add GPU support to training container:

```yaml
training:
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
```

### External Storage

Replace local Iceberg warehouse with S3:

```yaml
iceberg:
  catalog_type: "glue"  # or "hive"
  warehouse_path: "s3://your-bucket/warehouse"
```

## Troubleshooting

### Issue: Flink job fails to start

**Solution**: Check Flink logs:
```bash
docker logs flink-jobmanager
docker logs flink-taskmanager
```

### Issue: Out of memory during training

**Solution**: Reduce batch size or enable gradient checkpointing:
```yaml
training:
  dataloader:
    batch_size: 2  # Reduce from 4
  lightning:
    accumulate_grad_batches: 8  # Increase to maintain effective batch size
```

### Issue: Kafka consumer lag

**Solution**: Scale Flink task managers or increase parallelism:
```yaml
flink:
  parallelism: 4  # Increase from 2
```

## Development

### Run Tests

```bash
pytest tests/ -v --cov=src
```

### Format Code

```bash
black src/
isort src/
flake8 src/
```

### Jupyter Notebooks

```bash
jupyter notebook notebooks/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and add tests
4. Run linting and tests
5. Submit a pull request

## License

MIT License - see LICENSE file

## Acknowledgments

- Apache Kafka, Flink, Iceberg, Airflow communities
- HuggingFace Transformers and PEFT
- PyTorch Lightning team

## Support

For issues and questions:
- GitHub Issues: <repository-url>/issues
- Documentation: <docs-url>

---

Built with ❤️ for MLOps
