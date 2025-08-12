from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import time
import psutil
import logging
from typing import Dict, Any
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SentimentRequest(BaseModel):
    text: str


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    processing_time: float


class SentimentClassifier:
    """Encapsulated sentiment classification model"""

    def __init__(self, model_name: str = None):
        """Initialize the sentiment classifier"""
        # Use environment variable or default to custom model locally, pretrained in Docker
        if model_name is None:
            model_name = os.getenv("MODEL_PATH", "./model_output")
            # Fallback to pretrained if custom model doesn't exist
            if not os.path.exists(model_name):
                model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        self.model_name = model_name
        self.classifier = None
        self.load_model()

    def load_model(self):
        """Load the pre-trained sentiment model"""
        try:
            logger.info(f"Loading model: {self.model_name}")
            self.classifier = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                device=-1  # Use CPU
            )
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            # Fallback to a simpler model
            self.classifier = pipeline("sentiment-analysis", device=-1)

    def predict(self, text: str) -> Dict[str, Any]:
        """Predict sentiment for given text"""
        if not self.classifier:
            raise ValueError("Model not loaded")

        start_time = time.time()

        try:
            # Get prediction
            result = self.classifier(text)[0]

            # Map labels to standard format
            label_mapping = {
                'NEGATIVE': 'negative',
                'POSITIVE': 'positive',
                'NEUTRAL': 'neutral',
                'LABEL_0': 'negative',
                'LABEL_1': 'neutral',
                'LABEL_2': 'positive'
            }

            sentiment = label_mapping.get(result['label'], result['label'].lower())
            confidence = result['score']

            processing_time = time.time() - start_time

            return {
                'sentiment': sentiment,
                'confidence': confidence,
                'processing_time': processing_time
            }

        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise

    def get_model_info(self) -> Dict[str, str]:
        """Get model information"""
        return {
            'model_name': self.model_name,
            'model_type': 'transformer-based sentiment classifier'
        }


# Initialize FastAPI app
app = FastAPI(
    title="Vehicle Insurance Sentiment API",
    description="API for sentiment classification of vehicle insurance feedback",
    version="1.0.0"
)

# Initialize sentiment classifier
sentiment_model = SentimentClassifier()


@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Vehicle Insurance Sentiment API is running"}


@app.get("/health")
async def health_check():
    """Detailed health check with system metrics"""
    cpu_percent = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()

    return {
        "status": "healthy",
        "cpu_usage": f"{cpu_percent}%",
        "memory_usage": f"{memory.percent}%",
        "memory_available": f"{memory.available / (1024 ** 3):.2f} GB"
    }


@app.get("/model/info")
async def model_info():
    """Get model information"""
    return sentiment_model.get_model_info()


@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: SentimentRequest):
    """Predict sentiment for insurance feedback text"""
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        result = sentiment_model.predict(request.text)

        return SentimentResponse(
            sentiment=result['sentiment'],
            confidence=result['confidence'],
            processing_time=result['processing_time']
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Model error: {str(e)}")
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/predict/batch")
async def predict_sentiment_batch(texts: list[str]):
    """Predict sentiment for multiple texts"""
    try:
        results = []
        total_start_time = time.time()

        for text in texts:
            if text.strip():
                result = sentiment_model.predict(text)
                results.append({
                    "text": text[:100] + "..." if len(text) > 100 else text,
                    "sentiment": result['sentiment'],
                    "confidence": result['confidence']
                })

        total_processing_time = time.time() - total_start_time

        return {
            "results": results,
            "total_processing_time": total_processing_time,
            "average_time_per_text": total_processing_time / len(texts) if texts else 0
        }

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)