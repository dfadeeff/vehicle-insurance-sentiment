import pytest
import asyncio
from fastapi.testclient import TestClient
from main import app, SentimentClassifier
import time

# Create test client
client = TestClient(app)


class TestSentimentAPI:
    """Test suite for the Sentiment Classification API"""

    def test_root_endpoint(self):
        """Test the root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        assert "message" in response.json()

    def test_health_check(self):
        """Test the health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "cpu_usage" in data
        assert "memory_usage" in data

    def test_model_info(self):
        """Test the model info endpoint"""
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "model_name" in data
        assert "model_type" in data

    def test_predict_positive_sentiment(self):
        """Test prediction with positive sentiment text"""
        response = client.post(
            "/predict",
            json={"text": "The insurance claim process was excellent and very fast!"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "sentiment" in data
        assert "confidence" in data
        assert "processing_time" in data
        assert isinstance(data["confidence"], float)
        assert 0 <= data["confidence"] <= 1

    def test_predict_negative_sentiment(self):
        """Test prediction with negative sentiment text"""
        response = client.post(
            "/predict",
            json={"text": "I'm extremely disappointed with the lengthy and unsatisfactory claim process"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "sentiment" in data
        assert "confidence" in data
        assert "processing_time" in data

    def test_predict_empty_text(self):
        """Test prediction with empty text"""
        response = client.post(
            "/predict",
            json={"text": ""}
        )
        assert response.status_code == 400

    def test_predict_whitespace_only(self):
        """Test prediction with whitespace only"""
        response = client.post(
            "/predict",
            json={"text": "   "}
        )
        assert response.status_code == 400

    def test_predict_batch(self):
        """Test batch prediction"""
        texts = [
            "Great service, very satisfied!",
            "Terrible experience, very disappointed",
            "Average service, nothing special"
        ]
        response = client.post("/predict/batch", json=texts)
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "total_processing_time" in data
        assert "average_time_per_text" in data
        assert len(data["results"]) == 3

    def test_predict_batch_empty_list(self):
        """Test batch prediction with empty list"""
        response = client.post("/predict/batch", json=[])
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 0

    def test_performance_benchmark(self):
        """Test API performance and latency"""
        test_text = "The insurance claim process was satisfactory but could be improved"

        # Measure response times for multiple requests
        response_times = []
        for _ in range(10):
            start_time = time.time()
            response = client.post("/predict", json={"text": test_text})
            end_time = time.time()

            assert response.status_code == 200
            response_times.append(end_time - start_time)

        avg_response_time = sum(response_times) / len(response_times)
        max_response_time = max(response_times)

        # Log performance metrics
        print(f"\nPerformance Metrics:")
        print(f"Average Response Time: {avg_response_time:.3f}s")
        print(f"Max Response Time: {max_response_time:.3f}s")
        print(f"Min Response Time: {min(response_times):.3f}s")

        # Assert reasonable performance (adjust thresholds as needed)
        assert avg_response_time < 5.0  # Average should be under 5 seconds
        assert max_response_time < 10.0  # Max should be under 10 seconds


class TestSentimentClassifier:
    """Test suite for the SentimentClassifier class"""

    @pytest.fixture
    def classifier(self):
        """Create a SentimentClassifier instance for testing"""
        return SentimentClassifier()

    def test_classifier_initialization(self, classifier):
        """Test classifier initialization"""
        assert classifier.classifier is not None
        assert classifier.model_name is not None

    def test_classifier_predict(self, classifier):
        """Test classifier prediction method"""
        result = classifier.predict("This is a great service!")
        assert "sentiment" in result
        assert "confidence" in result
        assert "processing_time" in result
        assert isinstance(result["confidence"], float)
        assert result["processing_time"] >= 0

    def test_classifier_model_info(self, classifier):
        """Test classifier model info method"""
        info = classifier.get_model_info()
        assert "model_name" in info
        assert "model_type" in info

    def test_classifier_german_text(self, classifier):
        """Test classifier with German text (insurance domain)"""
        german_text = "Ich bin sehr unzufrieden mit dem Versicherungsprozess"
        result = classifier.predict(german_text)
        assert "sentiment" in result
        assert "confidence" in result

    def test_classifier_long_text(self, classifier):
        """Test classifier with long text"""
        long_text = "The insurance claim process " * 50  # Very long text
        result = classifier.predict(long_text)
        assert "sentiment" in result
        assert "confidence" in result


if __name__ == "__main__":
    pytest.main(["-v", "test_main.py"])