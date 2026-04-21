# train_and_evaluate.py
# Fine-tune bert-base-uncased on the AG News dataset
# Run this script if you want to train the model yourself.
# Requirements: GPU recommended. CPU training will be very slow.
# Skip this file if using the pre-trained model in app.py.

# ============================================================
# STEP 1: Install dependencies before running
# pip install transformers datasets scikit-learn torch
# ============================================================

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, f1_score
import torch

# ============================================================
# STEP 2: Configuration
# ============================================================
MODEL_NAME  = "bert-base-uncased"
OUTPUT_DIR  = "./bert-agnews-finetuned"
NUM_LABELS  = 4
MAX_LENGTH  = 128
BATCH_SIZE  = 16
EPOCHS      = 3
LEARNING_RATE = 2e-5

# AG News label mapping
LABEL_NAMES = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Science / Technology",
}

print("=" * 60)
print("  BERT Fine-Tuning on AG News Dataset")
print("=" * 60)

# ============================================================
# STEP 3: Load AG News Dataset from Hugging Face
# ============================================================
print("\nSTEP 3: Loading AG News dataset...")
dataset = load_dataset("ag_news")

print(f"Train samples : {len(dataset['train'])}")
print(f"Test  samples : {len(dataset['test'])}")
print(f"\nSample record:\n{dataset['train'][0]}")

# Use a subset to speed up training on CPU
# Remove the next two lines to train on the full dataset
dataset["train"] = dataset["train"].shuffle(seed=42).select(range(8000))
dataset["test"]  = dataset["test"].shuffle(seed=42).select(range(2000))

# ============================================================
# STEP 4: Tokenize the Dataset
# ============================================================
print("\nSTEP 4: Tokenizing...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        padding=False,          # DataCollatorWithPadding handles this
        max_length=MAX_LENGTH,
    )

tokenized = dataset.map(tokenize, batched=True)
tokenized = tokenized.rename_column("label", "labels")
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

print("Tokenization complete.")

# ============================================================
# STEP 5: Load Pre-trained BERT Model
# ============================================================
print("\nSTEP 5: Loading BERT model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    id2label=LABEL_NAMES,
    label2id={v: k for k, v in LABEL_NAMES.items()},
)

# ============================================================
# STEP 6: Define Evaluation Metrics
# ============================================================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions    = np.argmax(logits, axis=-1)
    accuracy       = accuracy_score(labels, predictions)
    f1             = f1_score(labels, predictions, average="weighted")
    return {"accuracy": accuracy, "f1": f1}

# ============================================================
# STEP 7: Training Arguments
# ============================================================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_dir="./logs",
    logging_steps=50,
    fp16=torch.cuda.is_available(),   # use fp16 only if GPU available
    report_to="none",
)

# ============================================================
# STEP 8: Train
# ============================================================
print("\nSTEP 8: Starting training...")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()

# ============================================================
# STEP 9: Evaluate on Test Set
# ============================================================
print("\nSTEP 9: Evaluating on test set...")
results = trainer.evaluate()

print("\n--- Evaluation Results ---")
print(f"Accuracy : {results['eval_accuracy'] * 100:.2f}%")
print(f"F1 Score : {results['eval_f1']:.4f}")

# ============================================================
# STEP 10: Save the Fine-Tuned Model
# ============================================================
print("\nSTEP 10: Saving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to: {OUTPUT_DIR}")
print("\nTo use this model in app.py, change MODEL_NAME to:")
print(f"  '{OUTPUT_DIR}'")
