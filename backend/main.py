"""
FastAPI Backend for Financial Sentiment Analysis

This is the main API server that:
1. Loads the fine-tuned Phi-2 model on startup
2. Exposes REST endpoints for sentiment prediction
3. Provides model metadata for the frontend
4. Handles CORS for local development

WHY FASTAPI:
- Fast, modern Python web framework
- Automatic API documentation (Swagger UI)
- Built-in validation with Pydantic
- Async support for better performance
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict
import logging

# Import our model loader
import model_loader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Financial Sentiment Analyzer API",
    description="QLoRA-finetuned Phi-2 model for financial sentiment analysis",
    version="1.0.0",
)

# Configure CORS - allows the React frontend to call this API
# WHY CORS: Browsers block requests from frontend (localhost:5173) to backend (localhost:8000)
# without explicit permission for security reasons
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vite dev server
        "http://localhost:3000",  # Alternative React dev server
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)


# Pydantic models for request/response validation
# WHY PYDANTIC: Automatic validation, serialization, and documentation
class PredictRequest(BaseModel):
    """Request body for sentiment prediction"""
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Financial text to analyze",
        example="Revenue increased by 20% YoY, beating analyst expectations"
    )


class PredictResponse(BaseModel):
    """Response body for sentiment prediction"""
    text: str
    sentiment: str
    confidence_scores: Dict[str, float]
    model: str
    mock_mode: bool = False


class HealthResponse(BaseModel):
    """Response body for health check"""
    status: str
    model_loaded: bool
    mock_mode: bool
    message: str


# Startup event - load model when the server starts
# WHY STARTUP EVENT: Load model once at startup (not on every request)
# for better performance
@app.on_event("startup")
async def startup_event():
    """
    Load the fine-tuned model when the API starts.

    WHY ASYNC: Prevents blocking other startup tasks
    HOW IT WORKS: Attempts to load from ./model_output, falls back to mock mode if not found
    """
    logger.info("Starting Financial Sentiment Analyzer API...")
    logger.info("Attempting to load fine-tuned model...")

    success = model_loader.load_model("./model_output")

    if success:
        logger.info("✓ Model loaded successfully - real predictions enabled")
    else:
        logger.warning("✗ Model not loaded - running in MOCK MODE")
        logger.info("To enable real predictions, train the model using training/train.py")


# API Endpoints

@app.get("/", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    WHY THIS ENDPOINT:
    - Verifies the API is running
    - Shows whether the real model is loaded or in mock mode
    - Useful for monitoring and debugging

    Returns:
        Health status and model information
    """
    is_mock = model_loader.MOCK_MODE

    return {
        "status": "healthy",
        "model_loaded": not is_mock,
        "mock_mode": is_mock,
        "message": (
            "API is running in MOCK MODE. Train the model to enable real predictions."
            if is_mock
            else "API is running with fine-tuned model loaded."
        ),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Predict sentiment for financial text.

    WHY THIS DESIGN:
    - Uses Pydantic for automatic validation (text length, type checking)
    - Returns consistent format whether in mock or real mode
    - Includes confidence scores for transparency

    Args:
        request: PredictRequest with text to analyze

    Returns:
        PredictResponse with sentiment and confidence scores

    Raises:
        HTTPException: If prediction fails unexpectedly
    """
    try:
        # Call the model loader's predict function
        result = model_loader.predict_sentiment(request.text)
        return result

    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/model-info")
async def get_model_info():
    """
    Get information about the loaded model.

    WHY THIS ENDPOINT:
    - Shows model configuration and training details
    - Useful for understanding model capabilities
    - Great for portfolio demonstrations and interviews

    Returns:
        Model metadata including base model, method, dataset, and performance
    """
    return model_loader.get_model_info()


# Additional utility endpoint for testing
@app.get("/examples")
async def get_examples():
    """
    Get example financial phrases for testing.

    WHY THIS ENDPOINT:
    - Provides quick test cases for the API
    - Helps users understand the model's capabilities
    - Useful for frontend development

    Returns:
        List of example phrases with expected sentiments
    """
    return {
        "examples": [
            {
                "text": "Revenue surged 40% beating all estimates",
                "expected_sentiment": "positive"
            },
            {
                "text": "The company filed for bankruptcy protection",
                "expected_sentiment": "negative"
            },
            {
                "text": "Q3 results were in line with expectations",
                "expected_sentiment": "neutral"
            },
            {
                "text": "Operating margins improved significantly",
                "expected_sentiment": "positive"
            },
            {
                "text": "Massive layoffs announced amid restructuring",
                "expected_sentiment": "negative"
            },
            {
                "text": "Dividend maintained at current levels",
                "expected_sentiment": "neutral"
            },
        ]
    }


# Run the app (for development only - use uvicorn in production)
if __name__ == "__main__":
    import uvicorn

    # WHY host="0.0.0.0": Allows access from other machines (not just localhost)
    # WHY reload=True: Auto-reload on code changes (development only)
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
