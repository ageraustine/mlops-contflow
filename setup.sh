#!/bin/bash

# ContFlow Setup Script
# This script sets up the entire pipeline environment

set -e  # Exit on error

echo "=========================================="
echo "ContFlow - Continuous LLM Training Setup"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed. Please install Docker first."
    exit 1
fi

print_info "Docker found: $(docker --version)"

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null; then
    print_error "Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

print_info "Docker Compose found: $(docker-compose --version)"

# Create necessary directories
print_info "Creating project directories..."
mkdir -p data/raw data/processed models logs

# Create .gitkeep files
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch models/.gitkeep

# Copy .env.example to .env if not exists
if [ ! -f .env ]; then
    print_info "Creating .env file from template..."
    cp .env.example .env
    print_warning "Please edit .env file with your credentials"
else
    print_info ".env file already exists"
fi

# Create Python virtual environment
if [ ! -d ".venv" ]; then
    print_info "Creating Python virtual environment..."
    python3 -m venv .venv
else
    print_info "Virtual environment already exists"
fi

# Activate virtual environment and install dependencies
print_info "Installing Python dependencies..."
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

print_info "Python dependencies installed"

# Start Docker services
print_info "Starting Docker services..."
docker-compose up -d

print_info "Waiting for services to be ready..."
sleep 10

# Check service health
print_info "Checking service health..."

services=("kafka:9092" "postgres:5432" "mlflow:5000")
for service in "${services[@]}"; do
    IFS=':' read -r name port <<< "$service"
    if nc -z localhost "$port" 2>/dev/null; then
        print_info "$name is ready on port $port"
    else
        print_warning "$name may not be ready yet on port $port"
    fi
done

# Create Kafka topics
print_info "Creating Kafka topics..."
docker exec -it kafka kafka-topics.sh --create \
    --bootstrap-server localhost:9092 \
    --topic training-data-raw \
    --partitions 3 \
    --replication-factor 1 \
    --if-not-exists 2>/dev/null || print_warning "Topic may already exist"

docker exec -it kafka kafka-topics.sh --create \
    --bootstrap-server localhost:9092 \
    --topic training-data-processed \
    --partitions 3 \
    --replication-factor 1 \
    --if-not-exists 2>/dev/null || print_warning "Topic may already exist"

print_info "Kafka topics created"

# Initialize Airflow
print_info "Initializing Airflow (this may take a minute)..."
docker-compose up -d airflow-init
sleep 20

print_info "Setup complete!"
echo ""
echo "=========================================="
echo "Access the services:"
echo "=========================================="
echo "  Kafka UI:        http://localhost:8080"
echo "  Flink Dashboard: http://localhost:8081"
echo "  Airflow:         http://localhost:8082 (admin/admin)"
echo "  MLflow:          http://localhost:5000"
echo "  MinIO Console:   http://localhost:9001 (minioadmin/minioadmin)"
echo ""
echo "=========================================="
echo "Quick Start Commands:"
echo "=========================================="
echo "  # Activate virtual environment"
echo "  source .venv/bin/activate"
echo ""
echo "  # Produce sample data to Kafka"
echo "  python -m src.kafka.producer --num-samples 1000"
echo ""
echo "  # Start Flink preprocessing job"
echo "  python -m src.flink.preprocessing_job --mode sql"
echo ""
echo "  # Run training"
echo "  python -m src.training.train_pipeline --mode train"
echo ""
echo "  # Stop all services"
echo "  docker-compose down"
echo ""
echo "=========================================="
echo "For more information, see README.md"
echo "=========================================="
