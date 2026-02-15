"""
QLoRA Fine-Tuning Script for Financial Sentiment Analysis
Base Model: Microsoft Phi-2 (2.7B parameters)
Dataset: Financial PhraseBank

═══════════════════════════════════════════════════════════════════════════════
WHAT IS QLORA? (Interview-Ready Explanation)
═══════════════════════════════════════════════════════════════════════════════

QLoRA (Quantized Low-Rank Adaptation) combines two powerful techniques:

1. QUANTIZATION (4-bit):
   - Reduces model size from 32-bit to 4-bit precision (~75% reduction)
   - Converts 2.7B parameters from ~10GB to ~2.5GB in memory
   - Makes fine-tuning possible on consumer GPUs (Colab, Kaggle)
   - Uses "NF4" (Normal Float 4-bit) - optimized for neural network weights

2. LORA (Low-Rank Adaptation):
   - Instead of updating all 2.7B parameters, we add small "adapter" matrices
   - Only trains ~0.5M new parameters (the adapters), keeping base model frozen
   - Adapters are low-rank matrices: W = W_base + A × B (where A, B are small)
   - Rank=16 means each adapter is decomposed into 2 matrices of rank 16
   - This is why we can fine-tune with minimal GPU memory and time

3. WHY QLORA IS POWERFUL:
   - Fine-tune large models on a single consumer GPU (16GB VRAM)
   - Training time: ~30-60 minutes (vs hours for full fine-tuning)
   - Adapter weights: ~10-50MB (vs GBs for full model)
   - Performance: Nearly matches full fine-tuning quality

═══════════════════════════════════════════════════════════════════════════════
"""

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1: SETUP & IMPORTS
# ═══════════════════════════════════════════════════════════════════════════

# If running on Google Colab, uncomment and run these installation commands:


import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
# WHY: Ensures consistent results across runs (important for research and debugging)
torch.manual_seed(42)
np.random.seed(42)

print("🚀 Starting QLoRA Fine-Tuning for Financial Sentiment Analysis")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2: LOAD DATASET
# ═══════════════════════════════════════════════════════════════════════════

print("\n📊 SECTION 2: Loading Financial PhraseBank Dataset")
print("-" * 70)

# Load the Financial PhraseBank dataset
# WHY "sentences_allagree": Uses only sentences where all annotators agreed (higher quality)
# Dataset has ~2,200 sentences with 3 classes: negative (0), neutral (1), positive (2)
dataset = load_dataset("financial_phrasebank", "sentences_allagree")

print(f"✓ Dataset loaded successfully")
print(f"  Total samples: {len(dataset['train'])}")
print(f"  Example: {dataset['train'][0]}")

# Split into train/test (80/20)
# WHY SPLIT: Need separate test set to evaluate generalization (never seen during training)
dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)

print(f"\n  Training samples: {len(dataset['train'])}")
print(f"  Test samples: {len(dataset['test'])}")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3: LOAD PHI-2 IN 4-BIT (QUANTIZATION)
# ═══════════════════════════════════════════════════════════════════════════

print("\n🔢 SECTION 3: Loading Phi-2 with 4-bit Quantization")
print("-" * 70)

# Model configuration
MODEL_NAME = "microsoft/phi-2"
OUTPUT_DIR = "/content/model_output"  # Save to backend directory

# Configure 4-bit quantization
# WHY THIS CONFIG:
# - load_in_4bit=True: Loads model in 4-bit precision (reduces memory by ~75%)
# - bnb_4bit_quant_type="nf4": Uses NormalFloat4, optimized for neural network weights
# - bnb_4bit_compute_dtype=float16: Uses float16 for computations (faster on GPU)
# - bnb_4bit_use_double_quant=True: Quantizes the quantization constants (saves more memory)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print(f"Loading model: {MODEL_NAME}")
print(f"Quantization: 4-bit NF4")

# Load tokenizer
# WHY trust_remote_code=True: Phi-2 uses custom code (required for this model)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

# Set padding token (phi-2 doesn't have one by default)
# WHY: Required for batch processing - pads sequences to same length
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model in 4-bit
# WHY num_labels=3: Financial PhraseBank has 3 classes (negative, neutral, positive)
# WHY quantization_config: Applies 4-bit quantization automatically during loading
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    quantization_config=bnb_config,
    device_map="auto",  # Automatically distributes model across available devices
    trust_remote_code=True,
)

# NOW set the padding token ID (AFTER model is loaded)
model.config.pad_token_id = tokenizer.pad_token_id

print(f"✓ Model loaded in 4-bit precision")
print(f"  Device: {model.device}")
print(f"  Memory footprint: ~2.5GB (vs ~10GB in full precision)")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4: APPLY LORA ADAPTERS
# ═══════════════════════════════════════════════════════════════════════════

print("\n🔧 SECTION 4: Applying LoRA Adapters")
print("-" * 70)

# Prepare model for k-bit training
# WHY: Enables gradient computation for quantized model (required for training)
model = prepare_model_for_kbit_training(model)

# Configure LoRA
# WHY THESE PARAMETERS:
# - r=16: Rank of adapter matrices (higher = more capacity, but more memory)
# - lora_alpha=32: Scaling factor (typically 2×r)
# - target_modules: Which layers to add adapters to (query & value projections)
# - lora_dropout=0.05: Regularization to prevent overfitting
# - bias="none": Don't adapt bias terms (saves memory, minimal impact)
# - task_type="SEQ_CLS": Sequence classification task
# - modules_to_save: CRITICAL! Save classification head with adapters
lora_config = LoraConfig(
    r=16,  # Rank of the adapter matrices
    lora_alpha=32,  # Scaling factor
    target_modules=["q_proj", "v_proj"],  # Apply LoRA to attention query and value
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_CLS",  # Sequence classification
    modules_to_save=["score"],  # CRITICAL: Save classification head (fixes 2-class bug)
)

# Add LoRA adapters to the model
model = get_peft_model(model, lora_config)

# Print trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())

print(f"✓ LoRA adapters applied successfully")
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Trainable %: {100 * trainable_params / total_params:.2f}%")
print(f"  → Only training {trainable_params:,} params (vs {total_params:,} full fine-tuning)!")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5: TOKENIZE DATASET
# ═══════════════════════════════════════════════════════════════════════════

print("\n📝 SECTION 5: Tokenizing Dataset")
print("-" * 70)


def tokenize_function(examples):
    """
    Tokenize text for the model.

    WHY THIS FUNCTION:
    - Converts text to numerical token IDs (model input format)
    - truncation=True: Cuts text longer than max_length (prevents errors)
    - padding=False: Padding done by DataCollator later (more efficient)
    """
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=512,  # Phi-2 supports up to 2048, but 512 is faster and sufficient
    )


# Apply tokenization to all samples
# WHY batched=True: Processes multiple samples at once (faster)
# WHY remove_columns: Removes original text (keep only tokens and labels)
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["sentence"],
)

print(f"✓ Dataset tokenized successfully")
print(f"  Example tokens shape: {len(tokenized_dataset['train'][0]['input_ids'])} tokens")

# Data collator - handles padding dynamically
# WHY DYNAMIC PADDING: Pads each batch to max length in that batch (not global max)
# This is more efficient than padding everything to 512 tokens
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6: TRAINING CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

print("\n⚙️  SECTION 6: Configuring Training")
print("-" * 70)

# Training hyperparameters
# WHY THESE VALUES:
# - num_train_epochs=3: 3 passes through dataset (more = better, but slower)
# - per_device_train_batch_size=4: Process 4 samples at once (limited by memory)
# - gradient_accumulation_steps=4: Accumulate gradients over 4 steps (effective batch=16)
# - learning_rate=2e-4: Learning rate for LoRA (higher than full fine-tuning, 5e-5)
# - fp16=True: Use 16-bit precision (faster, less memory)
# - logging_steps=10: Log metrics every 10 steps
# - evaluation_strategy="epoch": Evaluate at end of each epoch
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,  # Effective batch size = 4 × 4 = 16
    learning_rate=2e-4,
    weight_decay=0.01,  # L2 regularization
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=True,  # Use mixed precision training
    report_to="none",  # Disable wandb/tensorboard logging
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
)

print(f"✓ Training configuration set")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Total training steps: ~{len(tokenized_dataset['train']) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps) * training_args.num_train_epochs}")


# Metrics function for evaluation
def compute_metrics(eval_pred):
    """
    Compute accuracy and F1 score during evaluation.

    WHY THESE METRICS:
    - Accuracy: % of correct predictions (intuitive)
    - F1 (macro): Harmonic mean of precision & recall, averaged across classes
      (better than accuracy for imbalanced datasets)
    """
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)  # Convert logits to class predictions

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro"),
    }


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7: TRAINING
# ═══════════════════════════════════════════════════════════════════════════

print("\n🏋️  SECTION 7: Starting Training")
print("-" * 70)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    # tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# Train the model
print("Training started... (this will take ~30-60 minutes on Colab GPU)")
print("=" * 70)

trainer.train()

print("\n" + "=" * 70)
print("✓ Training completed!")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 8: SAVE MODEL
# ═══════════════════════════════════════════════════════════════════════════

print("\n💾 SECTION 8: Saving Fine-tuned Model")
print("-" * 70)

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Save the fine-tuned model and tokenizer
# WHY save_pretrained: Saves model, tokenizer, and config in HuggingFace format
# This includes LoRA adapters, so the backend can load them
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# IMPORTANT: Explicitly save the model config with correct num_labels
# WHY: Ensures the classification head configuration is saved correctly
model.config.save_pretrained(OUTPUT_DIR)

# Verify that config.json was created
config_path = os.path.join(OUTPUT_DIR, "config.json")
if os.path.exists(config_path):
    print(f"✓ Config verified: {config_path}")
else:
    print(f"⚠️  Warning: config.json not found, creating manually...")
    # Manually create config if it doesn't exist
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(MODEL_NAME, num_labels=3)
    config.save_pretrained(OUTPUT_DIR)

print(f"✓ Model saved to: {OUTPUT_DIR}")
print(f"  Files saved:")
print(f"    - config.json (with num_labels=3)")
print(f"    - adapter_config.json (LoRA adapters)")
print(f"    - adapter_model.safetensors")
print(f"    - tokenizer files")

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 9: QUICK EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

print("\n📈 SECTION 9: Evaluating on Test Set")
print("-" * 70)

# Evaluate on test set
eval_results = trainer.evaluate()

print(f"✓ Evaluation completed")
print(f"  Test Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"  Test F1 (macro): {eval_results['eval_f1_macro']:.4f}")
print(f"  Test Loss: {eval_results['eval_loss']:.4f}")

# Generate predictions for classification report
predictions = trainer.predict(tokenized_dataset["test"])
pred_labels = np.argmax(predictions.predictions, axis=1)
true_labels = predictions.label_ids

# Print classification report
print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print(classification_report(
    true_labels,
    pred_labels,
    target_names=["Negative", "Neutral", "Positive"],
    digits=4
))

# ═══════════════════════════════════════════════════════════════════════════
# SECTION 10: TEST WITH EXAMPLES
# ═══════════════════════════════════════════════════════════════════════════

print("\n🧪 SECTION 10: Testing with Example Phrases")
print("-" * 70)

# Test with example financial phrases
test_phrases = [
    "Revenue surged 40% beating all estimates",
    "The company filed for bankruptcy protection",
    "Q3 results were in line with expectations",
    "Operating margins improved significantly",
]

label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

print("\nExample Predictions:")
for phrase in test_phrases:
    inputs = tokenizer(phrase, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=-1).item()

    print(f"  '{phrase}'")
    print(f"    → {label_map[prediction]}\n")

print("=" * 70)
print("🎉 FINE-TUNING COMPLETE!")
print("=" * 70)
print(f"\nNext steps:")
print(f"1. Copy {OUTPUT_DIR} to your backend/model_output directory")
print(f"2. Start the FastAPI backend: cd ../backend && uvicorn main:app --reload")
print(f"3. Start the React frontend: cd ../frontend && npm run dev")
print(f"4. Test the full-stack application!")
