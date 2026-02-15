"""
Evaluation Script for Fine-tuned Financial Sentiment Model

This script:
1. Loads the fine-tuned model from ../backend/model_output
2. Evaluates on the Financial PhraseBank test set
3. Computes accuracy, F1 score, and classification report
4. Generates and saves a confusion matrix visualization

WHY THIS SCRIPT:
- Provides comprehensive evaluation metrics for the portfolio
- Confusion matrix shows which classes are confused (great for interviews)
- Separates evaluation from training (better code organization)
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Configuration
MODEL_PATH = "../backend/model_output"
OUTPUT_DIR = "./evaluation_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("📊 FINANCIAL SENTIMENT MODEL EVALUATION")
print("=" * 70)

# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: LOAD MODEL AND TOKENIZER
# ═══════════════════════════════════════════════════════════════════════════

print("\n📂 Loading model from:", MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print(f"❌ Error: Model not found at {MODEL_PATH}")
    print("Please train the model first using train.py")
    exit(1)

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    device_map="auto",  # Automatically use GPU if available
    trust_remote_code=True,
)

print("✓ Model and tokenizer loaded successfully")
print(f"  Device: {next(model.parameters()).device}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: LOAD TEST DATASET
# ═══════════════════════════════════════════════════════════════════════════

print("\n📊 Loading Financial PhraseBank dataset...")

# Load dataset (same as training)
dataset = load_dataset("financial_phrasebank", "sentences_allagree")
dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)
test_dataset = dataset["test"]

print(f"✓ Test set loaded: {len(test_dataset)} samples")


# Tokenization function
def tokenize_function(examples):
    """Tokenize text for the model"""
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=512,
    )


# Tokenize test set
tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["sentence"],
)

# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: RUN INFERENCE
# ═══════════════════════════════════════════════════════════════════════════

print("\n🔮 Running inference on test set...")

# Use Trainer for efficient batch inference
# WHY TRAINER: Handles batching, device placement, and progress tracking
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./tmp",
        per_device_eval_batch_size=16,
        fp16=torch.cuda.is_available(),  # Use fp16 if GPU available
    ),
)

# Get predictions
predictions = trainer.predict(tokenized_test)
pred_labels = np.argmax(predictions.predictions, axis=1)
true_labels = predictions.label_ids

print("✓ Inference completed")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: COMPUTE METRICS
# ═══════════════════════════════════════════════════════════════════════════

print("\n📈 Computing evaluation metrics...")

# Accuracy
accuracy = accuracy_score(true_labels, pred_labels)

# F1 Scores
f1_macro = f1_score(true_labels, pred_labels, average="macro")
f1_weighted = f1_score(true_labels, pred_labels, average="weighted")

# Per-class F1
f1_per_class = f1_score(true_labels, pred_labels, average=None)

print("\n" + "=" * 70)
print("EVALUATION RESULTS")
print("=" * 70)
print(f"\n📊 Overall Metrics:")
print(f"  Accuracy:      {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  F1 (macro):    {f1_macro:.4f}")
print(f"  F1 (weighted): {f1_weighted:.4f}")

print(f"\n📊 Per-Class F1 Scores:")
print(f"  Negative: {f1_per_class[0]:.4f}")
print(f"  Neutral:  {f1_per_class[1]:.4f}")
print(f"  Positive: {f1_per_class[2]:.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: CLASSIFICATION REPORT
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 70)

class_names = ["Negative", "Neutral", "Positive"]
report = classification_report(
    true_labels,
    pred_labels,
    target_names=class_names,
    digits=4
)
print(report)

# Save report to file
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
    f.write("FINANCIAL SENTIMENT MODEL - EVALUATION REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Accuracy:      {accuracy:.4f}\n")
    f.write(f"F1 (macro):    {f1_macro:.4f}\n")
    f.write(f"F1 (weighted): {f1_weighted:.4f}\n\n")
    f.write("=" * 70 + "\n")
    f.write(report)

print(f"\n✓ Report saved to: {os.path.join(OUTPUT_DIR, 'classification_report.txt')}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: CONFUSION MATRIX VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════════

print("\n📊 Generating confusion matrix...")

# Compute confusion matrix
cm = confusion_matrix(true_labels, pred_labels)

# Create visualization
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    cbar_kws={'label': 'Count'}
)

plt.title('Confusion Matrix - Financial Sentiment Classification', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

# Add accuracy to the plot
plt.text(
    1.5, -0.3,
    f'Overall Accuracy: {accuracy:.2%}',
    fontsize=12,
    ha='center',
    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
)

plt.tight_layout()

# Save figure
output_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ Confusion matrix saved to: {output_path}")

# Also create a normalized version (percentages)
plt.figure(figsize=(10, 8))
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt='.2%',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names,
    cbar_kws={'label': 'Percentage'}
)

plt.title('Normalized Confusion Matrix - Financial Sentiment Classification',
          fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

plt.tight_layout()

# Save normalized figure
output_path_norm = os.path.join(OUTPUT_DIR, "confusion_matrix_normalized.png")
plt.savefig(output_path_norm, dpi=300, bbox_inches='tight')
print(f"✓ Normalized confusion matrix saved to: {output_path_norm}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

print("\n🔍 Performing error analysis...")

# Find misclassified examples
misclassified_indices = np.where(pred_labels != true_labels)[0]
num_errors = len(misclassified_indices)

print(f"\n📊 Error Statistics:")
print(f"  Total test samples: {len(true_labels)}")
print(f"  Correct predictions: {len(true_labels) - num_errors}")
print(f"  Misclassified: {num_errors} ({num_errors/len(true_labels)*100:.2f}%)")

# Show some misclassified examples (up to 10)
if num_errors > 0:
    print(f"\n❌ Example Misclassifications (showing up to 10):")
    print("-" * 70)

    for i, idx in enumerate(misclassified_indices[:10]):
        text = test_dataset[int(idx)]["sentence"]
        true_label = class_names[true_labels[idx]]
        pred_label = class_names[pred_labels[idx]]

        print(f"\n{i+1}. Text: '{text}'")
        print(f"   True: {true_label} | Predicted: {pred_label}")

    # Save error analysis to file
    with open(os.path.join(OUTPUT_DIR, "error_analysis.txt"), "w") as f:
        f.write("ERROR ANALYSIS - MISCLASSIFIED EXAMPLES\n")
        f.write("=" * 70 + "\n\n")

        for i, idx in enumerate(misclassified_indices):
            text = test_dataset[int(idx)]["sentence"]
            true_label = class_names[true_labels[idx]]
            pred_label = class_names[pred_labels[idx]]

            f.write(f"{i+1}. Text: '{text}'\n")
            f.write(f"   True: {true_label} | Predicted: {pred_label}\n\n")

    print(f"\n✓ Full error analysis saved to: {os.path.join(OUTPUT_DIR, 'error_analysis.txt')}")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("✅ EVALUATION COMPLETE!")
print("=" * 70)
print(f"\nResults saved to: {OUTPUT_DIR}/")
print("  - classification_report.txt")
print("  - confusion_matrix.png")
print("  - confusion_matrix_normalized.png")
print("  - error_analysis.txt")
print("\n" + "=" * 70)
