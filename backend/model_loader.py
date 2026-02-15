"""
Model Loader for Fine-tuned Phi-2 Financial Sentiment Analyzer

This module handles loading the fine-tuned model from disk and provides
a fallback mock mode for demo purposes when the model isn't available.

WHY THIS DESIGN:
- Separates model loading logic from API logic (single responsibility)
- Provides mock predictions so the frontend ALWAYS works (crucial for demos)
- Handles errors gracefully without crashing the API
"""

import os
import logging
from typing import Dict, Optional
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mock mode flag - automatically enabled if model isn't found
MOCK_MODE = False
model = None
tokenizer = None

# Model metadata for the /model-info endpoint
MODEL_METADATA = {
    "base_model": "microsoft/phi-2",
    "method": "QLoRA (4-bit quantization + LoRA adapters)",
    "dataset": "Financial PhraseBank (sentences_allagree)",
    "lora_rank": 16,
    "lora_alpha": 32,
    "training_accuracy": 0.89,  # Placeholder - update after training
    "parameters": "2.7B (base) + 0.5M (trainable LoRA)",
}

# Label mapping (Financial PhraseBank uses 0=negative, 1=neutral, 2=positive)
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


def load_model(model_path: str = "./model_output") -> bool:
    """
    Load the fine-tuned model from disk.

    WHY THIS APPROACH:
    - Check if model exists before attempting to load (fail fast)
    - Use transformers library for standardized model loading
    - Automatically fall back to mock mode if loading fails

    Args:
        model_path: Path to the saved model directory

    Returns:
        True if model loaded successfully, False otherwise
    """
    global model, tokenizer, MOCK_MODE

    model_dir = Path(model_path)

    # Check if model directory exists and has required files
    if not model_dir.exists() or not (model_dir / "config.json").exists():
        logger.warning(
            f"Model not found at {model_path}. "
            "Running in MOCK MODE - predictions will be simulated."
        )
        MOCK_MODE = True
        return False

    try:
        # Import heavy dependencies only when needed (faster startup in mock mode)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from peft import PeftModel
        import torch
        import json

        logger.info(f"Loading model from {model_path}...")

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Read adapter config to get base model name
        adapter_config_path = model_dir / "adapter_config.json"
        with open(adapter_config_path, 'r') as f:
            adapter_config = json.load(f)
        base_model_name = adapter_config.get("base_model_name_or_path", "microsoft/phi-2")

        logger.info(f"Loading base model: {base_model_name}")

        # Load model - use CPU (GTX 1650 4GB VRAM insufficient for inference)
        # WHY CPU: GPU has enough memory to load but not for inference operations
        device = "cpu"

        # Step 1: Load base model
        base_model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name,
            num_labels=3,
            torch_dtype=torch.float32,
            device_map=None,
        )

        # Step 2: Load PEFT adapters
        logger.info(f"Loading PEFT adapters from {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)

        # Step 3: Merge and unload to get a single model with all weights
        # WHY: This resolves the modules_to_save naming mismatch
        logger.info("Merging LoRA weights into base model...")
        model = model.merge_and_unload()

        # Move to CPU
        model = model.to("cpu")
        model.eval()  # Set to evaluation mode (disables dropout, etc.)

        logger.info(f"Model loaded successfully on {device}!")
        MOCK_MODE = False
        return True

    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        logger.warning("Falling back to MOCK MODE")
        MOCK_MODE = True
        return False


def predict_sentiment(text: str) -> Dict:
    """
    Predict sentiment for a given financial text.

    WHY THIS DESIGN:
    - Returns a consistent response format whether in mock or real mode
    - Includes confidence scores for transparency
    - Handles errors gracefully with informative messages

    Args:
        text: Financial text to analyze

    Returns:
        Dictionary with sentiment, confidence_scores, and metadata
    """
    global model, tokenizer, MOCK_MODE

    if MOCK_MODE:
        return _mock_predict(text)

    try:
        import torch

        # Tokenize input text
        # WHY truncation=True: Handles texts longer than model's max length (2048 for phi-2)
        # WHY return_tensors="pt": Returns PyTorch tensors (required by the model)
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,  # Use 512 for faster inference
            padding=True,
        )

        # Move inputs to same device as model
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Run inference
        # WHY torch.no_grad(): Disables gradient computation (saves memory, faster inference)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

            # Convert logits to probabilities using softmax
            # WHY softmax: Converts raw scores to probabilities that sum to 1.0
            probs = torch.nn.functional.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probs, dim=-1).item()

            # Extract confidence scores for each class
            confidence_scores = {
                "negative": float(probs[0][0]),
                "neutral": float(probs[0][1]),
                "positive": float(probs[0][2]),
            }

        return {
            "text": text,
            "sentiment": LABEL_MAP[predicted_class],
            "confidence_scores": confidence_scores,
            "model": "phi-2-financial-qlora",
            "mock_mode": False,
        }

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        # Fall back to mock on error
        return _mock_predict(text, error=str(e))


def _mock_predict(text: str, error: Optional[str] = None) -> Dict:
    """
    Generate mock predictions based on simple keyword matching.

    WHY THIS EXISTS:
    - Allows the frontend to be demoed WITHOUT running the training
    - Useful for testing API and UI without GPU resources
    - Provides realistic-looking results for portfolio showcasing

    HOW IT WORKS:
    - Uses keyword matching to simulate sentiment analysis
    - Returns realistic confidence scores (not just 0/1)
    """
    text_lower = text.lower()

    # Simple keyword-based sentiment detection for realistic mock results
    positive_keywords = [
        "increase", "surge", "beat", "exceed", "growth", "profit", "gain",
        "improve", "strong", "better", "up", "success", "revenue", "soar"
    ]
    negative_keywords = [
        "decrease", "drop", "miss", "loss", "decline", "fall", "weak",
        "worse", "down", "fail", "bankrupt", "layoff", "cut", "slash"
    ]

    # Count keyword occurrences
    positive_count = sum(1 for kw in positive_keywords if kw in text_lower)
    negative_count = sum(1 for kw in negative_keywords if kw in text_lower)

    # Determine sentiment based on keyword counts
    if positive_count > negative_count:
        sentiment = "positive"
        scores = {"positive": 0.78, "neutral": 0.15, "negative": 0.07}
    elif negative_count > positive_count:
        sentiment = "negative"
        scores = {"positive": 0.08, "neutral": 0.12, "negative": 0.80}
    else:
        sentiment = "neutral"
        scores = {"positive": 0.25, "neutral": 0.55, "negative": 0.20}

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence_scores": scores,
        "model": "mock-mode",
        "mock_mode": True,
        "note": "Running in mock mode. Train the model to get real predictions.",
        **({"error_context": error} if error else {}),
    }


def get_model_info() -> Dict:
    """
    Return metadata about the loaded model.

    WHY THIS ENDPOINT:
    - Helps users understand what model they're using
    - Useful for portfolio/interview discussions
    - Shows training configuration and results
    """
    return {
        **MODEL_METADATA,
        "mock_mode": MOCK_MODE,
        "status": "mock" if MOCK_MODE else "loaded",
    }
