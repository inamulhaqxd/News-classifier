# evaluate.py
# Evaluate the pre-trained AG News BERT model on the test set.
# Produces accuracy, F1 score, and a full classification report.
# Run: python evaluate.py

# ============================================================
# STEP 1: Imports
# ============================================================
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# STEP 2: Configuration
# Using the pre-fine-tuned model from Hugging Face Hub.
# This model was trained on the full AG News dataset.
# ============================================================
MODEL_NAME  = "fabriceyhc/bert-base-uncased-ag_news"
MAX_LENGTH  = 128
BATCH_SIZE  = 32
NUM_SAMPLES = 1000   # reduce to speed up; set None for full test set

LABEL_NAMES = ["World", "Sports", "Business", "Science / Technology"]

print("=" * 60)
print("  AG News BERT — Evaluation Report")
print("=" * 60)

# ============================================================
# STEP 3: Load Test Data
# ============================================================
print("\nLoading AG News test set...")
dataset = load_dataset("ag_news", split="test")

if NUM_SAMPLES:
    dataset = dataset.shuffle(seed=42).select(range(NUM_SAMPLES))

print(f"Evaluating on {len(dataset)} samples.")

# ============================================================
# STEP 4: Load Model and Tokenizer
# ============================================================
print("\nLoading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)
print(f"Running on: {device}")

# ============================================================
# STEP 5: Run Inference in Batches
# ============================================================
print("\nRunning inference...")

all_preds  = []
all_labels = []

texts  = dataset["text"]
labels = dataset["label"]

for i in range(0, len(texts), BATCH_SIZE):
    batch_texts  = texts[i : i + BATCH_SIZE]
    batch_labels = labels[i : i + BATCH_SIZE]

    encoded = tokenizer(
        batch_texts,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**encoded)

    preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
    all_preds.extend(preds)
    all_labels.extend(batch_labels)

    if (i // BATCH_SIZE) % 5 == 0:
        print(f"  Processed {min(i + BATCH_SIZE, len(texts))} / {len(texts)}")

# ============================================================
# STEP 6: Compute Metrics
# ============================================================
accuracy = accuracy_score(all_labels, all_preds)
f1_w     = f1_score(all_labels, all_preds, average="weighted")
f1_mac   = f1_score(all_labels, all_preds, average="macro")

print("\n--- Evaluation Results ---")
print(f"Accuracy          : {accuracy * 100:.2f}%")
print(f"F1 (weighted)     : {f1_w:.4f}")
print(f"F1 (macro)        : {f1_mac:.4f}")

print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=LABEL_NAMES))

# ============================================================
# STEP 7: Confusion Matrix Plot
# ============================================================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=LABEL_NAMES,
    yticklabels=LABEL_NAMES
)
plt.title("Confusion Matrix — BERT on AG News", fontsize=13)
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("\nConfusion matrix saved as confusion_matrix.png")
