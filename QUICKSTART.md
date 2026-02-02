# Quick Start Guide

Get the ContFlow pipeline running in 5 minutes!

## Prerequisites

- Docker & Docker Compose
- Python 3.10+
- 8GB+ RAM
- (Optional) NVIDIA GPU for training

## Step 1: Clone & Setup

```bash
# Clone repository
cd contflow

# Run setup script (installs dependencies and starts services)
chmod +x setup.sh
./setup.sh
```

The setup script will:
- Create virtual environment
- Install Python dependencies
- Start Docker services (Kafka, Flink, Airflow, MLflow, MinIO)
- Create Kafka topics
- Initialize Airflow

## Step 2: Verify Services

Check that all services are running:

```bash
docker-compose ps
```

All services should show as "Up" or "healthy".

### Access Web UIs

| Service | URL | Credentials |
|---------|-----|-------------|
| Kafka UI | http://localhost:8080 | - |
| Flink Dashboard | http://localhost:8081 | - |
| Airflow | http://localhost:8082 | admin/admin |
| MLflow | http://localhost:5000 | - |
| MinIO Console | http://localhost:9001 | minioadmin/minioadmin |

## Step 3: Test Data Pipeline

### 3a. Produce Sample Data to Kafka

```bash
# Activate virtual environment
source .venv/bin/activate

# Send 1000 sample training examples to Kafka
python -m src.kafka.producer \
    --bootstrap-servers localhost:9092 \
    --topic training-data-raw \
    --num-samples 1000 \
    --delay 0.01
```

You should see logs showing data being produced.

### 3b. View Data in Kafka UI

1. Open http://localhost:8080
2. Click on "local" cluster
3. Go to "Topics" → "training-data-raw"
4. You should see messages flowing in

## Step 4: Start Flink Preprocessing

The Flink job reads from Kafka, validates/cleans data, and writes to Iceberg.

```bash
# Start Flink preprocessing job (SQL mode recommended)
python -m src.flink.preprocessing_job \
    --config config/pipeline_config.yaml \
    --mode sql
```

This will:
- Read from `training-data-raw` topic
- Apply data quality checks
- Clean and normalize text
- Write to Iceberg table `processed_training_data`

**Monitor in Flink UI**: http://localhost:8081

## Step 5: Verify Iceberg Data

Check that processed data is in Iceberg:

```bash
# View Iceberg table statistics
python -m src.flink.iceberg_reader \
    --config config/pipeline_config.yaml \
    --action stats

# View sample data
python -m src.flink.iceberg_reader \
    --config config/pipeline_config.yaml \
    --action read
```

## Step 6: Run Training

Now train an LLM with the processed data!

```bash
# Run training pipeline
python -m src.training.train_pipeline \
    --config config/pipeline_config.yaml \
    --mode train
```

This will:
1. Extract training data from Iceberg
2. Create train/validation splits
3. Fine-tune the LLM using PEFT (LoRA)
4. Log metrics to MLflow
5. Save the trained model

**Default Model**: `meta-llama/Llama-2-7b-hf` (change in `config/pipeline_config.yaml`)

**Monitor Training**:
- Console: Progress bars and metrics
- MLflow: http://localhost:5000

Training time depends on:
- Dataset size
- Model size
- Hardware (GPU recommended)

## Step 7: Test Inference

After training completes:

```bash
# Test the trained model
python -m src.training.train_pipeline \
    --config config/pipeline_config.yaml \
    --mode test \
    --model-path ./models/checkpoints/final
```

This will run inference on sample prompts and show the results.

## Step 8: Schedule Weekly Training (Airflow)

### Enable Airflow DAG

1. Go to Airflow UI: http://localhost:8082
2. Login with `admin/admin`
3. Find the DAG: `weekly_llm_training`
4. Toggle it "On" (unpause)

The DAG will now run automatically every Sunday at midnight.

### Manual Trigger

To trigger training immediately:
1. Click on the DAG name
2. Click the "Play" button (▶) → "Trigger DAG"
3. Watch the progress in the Graph or Grid view

## Architecture Flow

```
1. Data Sources
   ↓
2. Kafka Producer (src.kafka.producer)
   ↓
3. Kafka Topic: training-data-raw
   ↓
4. Flink Preprocessing Job (src.flink.preprocessing_job)
   ↓ (validates, cleans)
5. Iceberg Table: processed_training_data
   ↓
6. Airflow DAG (weekly schedule)
   ↓
7. Training Pipeline (src.training.train_pipeline)
   ↓ (PyTorch Lightning + PEFT)
8. MLflow Model Registry
   ↓
9. Deployment
```

## Configuration

### Change Model

Edit `config/pipeline_config.yaml`:

```yaml
training:
  model:
    name: "google/flan-t5-base"  # Smaller model
    # name: "meta-llama/Llama-2-7b-hf"  # Default
```

### Change PEFT Method

```yaml
training:
  peft:
    method: "lora"  # Options: lora, prefix_tuning, p_tuning, prompt_tuning
    lora_r: 8
    lora_alpha: 32
```

### Change Training Schedule

Edit `src/airflow/weekly_training_dag.py`:

```python
schedule_interval="0 0 * * 0"  # Every Sunday at midnight
# Change to:
schedule_interval="0 0 * * 1"  # Every Monday at midnight
```

## Troubleshooting

### Services Not Starting

```bash
# Check logs
docker-compose logs kafka
docker-compose logs flink-jobmanager
docker-compose logs airflow-webserver

# Restart services
docker-compose restart
```

### Kafka Connection Error

```bash
# Verify Kafka is running
docker exec -it kafka kafka-topics.sh \
    --bootstrap-server localhost:9092 --list
```

### Flink Job Fails

```bash
# Check Flink logs
docker logs flink-jobmanager
docker logs flink-taskmanager

# Restart Flink
docker-compose restart flink-jobmanager flink-taskmanager
```

### Out of Memory During Training

Reduce batch size in `config/pipeline_config.yaml`:

```yaml
training:
  dataloader:
    batch_size: 2  # Reduce from 4
  lightning:
    accumulate_grad_batches: 8  # Increase to maintain effective batch size
```

## Stop Services

```bash
# Stop all services
docker-compose down

# Stop and remove volumes (WARNING: deletes all data)
docker-compose down -v
```

## Next Steps

- **Custom Data**: Modify `src/kafka/producer.py` to send your own data
- **Model Customization**: Experiment with different PEFT configurations
- **Production Deployment**: See README.md for production setup
- **Monitoring**: Set up Grafana dashboards for metrics
- **Scaling**: Increase Flink task managers for higher throughput

## Need Help?

- Check README.md for detailed documentation
- Review configuration in `config/pipeline_config.yaml`
- Check logs: `docker-compose logs <service-name>`

Happy training! 🚀
