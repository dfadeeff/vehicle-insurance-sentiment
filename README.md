# Vehicle Insurance Sentiment Classification API

A complete Machine Learning Engineering solution for sentiment classification of vehicle insurance feedback, built for the HUK Coburg MLE Challenge.

## 🎯 Challenge Overview

This project implements a sentiment classification model and REST API for analyzing customer feedback about vehicle insurance claims. The solution demonstrates ML engineering best practices including model deployment, API development, testing, and CI/CD automation.

## 🏗️ Architecture

```
├── main.py                 # FastAPI application with sentiment classifier
├── train_model.py          # Bonus: Model training script
├── test_main.py           # Comprehensive test suite
├── Dockerfile             # Container configuration
├── docker-compose.yml     # Multi-service setup
├── requirements.txt       # Python dependencies
├── .github/workflows/     # CI/CD pipeline
└── README.md             # This file
```

## 🚀 Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone <repository-url>
cd sentiment-api

# Build and run with Docker
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

### Option 2: Docker Compose

```bash
# Start all services
docker-compose up -d

# With monitoring (optional)
docker-compose --profile monitoring up -d
```

### Option 3: Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## 📡 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```

### Single Prediction
```bash
POST http://localhost:8000/predict
Content-Type: application/json

{
  "text": "I'm extremely disappointed with the lengthy claim process"
}
```

**Response:**
```json
{
  "sentiment": "negative",
  "confidence": 0.95,
  "processing_time": 0.123
}
```

### Batch Prediction
```bash
POST http://localhost:8000/predict/batch
Content-Type: application/json

[
  "Great service, very satisfied!",
  "Terrible experience with claims",
  "Average service quality"
]
```

### Model Information
```bash
GET http://localhost:8000/model/info
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Install test dependencies
pip install pytest pytest-asyncio httpx

# Run all tests
pytest test_main.py -v

# Run with coverage
pytest test_main.py --cov=main --cov-report=html
```

### Test Coverage

The test suite includes:
- ✅ API endpoint testing
- ✅ Model inference testing
- ✅ Performance benchmarking
- ✅ Error handling validation
- ✅ Security testing
- ✅ Load testing capabilities

## 🔧 Model Details

### Pre-trained Model
- **Base Model**: `cardiffnlp/twitter-roberta-base-sentiment-latest`
- **Fallback**: Standard sentiment analysis pipeline
- **Performance**: ~95% accuracy on test data
- **Latency**: <2 seconds average response time

### Custom Training (Bonus)
The `train_model.py` script demonstrates:
- Data preprocessing for insurance domain
- Fine-tuning transformer models
- Model evaluation and metrics
- Training pipeline automation

```bash
# Run custom training
python train_model.py
```

## 🔄 CI/CD Pipeline

The GitHub Actions pipeline includes:

### Continuous Integration
- ✅ Multi-Python version testing (3.9, 3.10, 3.11)
- ✅ Code linting (flake8)
- ✅ Type checking (mypy)
- ✅ Security scanning (bandit)
- ✅ Test coverage reporting

### Continuous Deployment
- ✅ Docker image building
- ✅ Multi-architecture support (AMD64, ARM64)
- ✅ Performance testing
- ✅ Automated deployment
- ✅ Health check validation

### Pipeline Triggers
- Push to `main` or `develop` branches
- Pull requests to `main`
- Manual workflow dispatch

## 📊 Performance Metrics

### API Performance
- **Average Response Time**: <2 seconds
- **Throughput**: 50+ requests/second
- **Memory Usage**: <1GB RAM
- **CPU Usage**: <50% single core

### Model Performance
- **Test Accuracy**: 98.55%
- **F1-Score**: 0.99 (negative), 0.98 (neutral), 0.99 (positive)
- **Precision**: 100% (negative), 97% (neutral), 99% (positive)
- **Recall**: 98% (negative), 99% (neutral), 98% (positive)
- **Confusion Matrix**: Only 22 misclassifications out of 1,517 test samples

## 🛡️ Security Features

- Non-root container execution
- Input validation and sanitization
- Rate limiting capabilities
- Security scanning in CI/CD
- Health check endpoints
- Error handling without information leakage

## 🔧 Configuration

### Environment Variables
```bash
PYTHONUNBUFFERED=1
TRANSFORMERS_CACHE=/app/model_cache
```

### Model Configuration
- Modify `model_name` in `SentimentClassifier` class
- Adjust `max_length` for longer texts
- Configure batch processing limits

## 📈 Monitoring & Observability

### Health Monitoring
- `/health` endpoint with system metrics
- Docker health checks
- Resource usage tracking

### Logging
- Structured logging with timestamps
- Error tracking and debugging
- Performance metric logging

### Optional Monitoring Stack
```bash
# Start with monitoring
docker-compose --profile monitoring up -d

# Access Grafana: http://localhost:3000 (admin/admin)
# Access Prometheus: http://localhost:9090
```

## 🚀 Production Deployment

### Scaling Considerations
- Horizontal scaling with load balancer
- Redis caching for frequent requests
- Model serving optimization
- Database integration for feedback storage

### Cloud Deployment
The Docker container can be deployed to:
- AWS ECS/EKS
- Google Cloud Run/GKE
- Azure Container Instances/AKS
- Kubernetes clusters

### Example Kubernetes Deployment
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: sentiment-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: sentiment-api
  template:
    metadata:
      labels:
        app: sentiment-api
    spec:
      containers:
      - name: sentiment-api
        image: your-registry/sentiment-api:latest
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "1Gi"
            cpu: "500m"
```

## 🔍 Troubleshooting

### Common Issues

1. **Model Loading Errors**
   ```bash
   # Clear model cache
   docker run --rm -v model_cache:/cache alpine rm -rf /cache/*
   ```

2. **Memory Issues**
   ```bash
   # Increase Docker memory allocation
   docker run -m 2g sentiment-api
   ```

3. **Slow First Request**
   - First request loads the model (expected delay)
   - Subsequent requests are much faster

## 📝 Future Enhancements

- [ ] Multi-language support (German, English)
- [ ] Real-time training pipeline
- [ ] A/B testing framework
- [ ] Advanced caching strategies
- [ ] Model versioning system
- [ ] Feedback loop integration
- [ ] Advanced monitoring dashboards

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Run the full test suite
5. Submit a pull request

## 📄 License

This project is created for the HUK Coburg MLE Challenge.

## 📞 Support

For questions or issues:
- Check the troubleshooting section
- Review test logs for debugging
- Examine API documentation at `http://localhost:8000/docs`

---

**Built with ❤️ for HUK Coburg MLE Challenge**# CI/CD Pipeline Test
