# app.py
# News Topic Classifier — Gradio Interface
# Model: fabriceyhc/bert-base-uncased-ag_news
# Pre-fine-tuned on AG News. No GPU or training required.
# Run: python app.py

# ============================================================
# STEP 1: Imports
# ============================================================
import gradio as gr
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# STEP 2: Configuration
# ============================================================
MODEL_NAME = "fabriceyhc/bert-base-uncased-ag_news"
MAX_LENGTH = 128

LABELS = ["World", "Sports", "Business", "Science / Technology"]

LABEL_DESCRIPTIONS = {
    "World":                 "International politics, conflicts, diplomacy, and global affairs.",
    "Sports":                "Athletic competitions, sports events, teams, and athletes.",
    "Business":              "Markets, economics, corporations, finance, and trade.",
    "Science / Technology":  "Scientific discoveries, technology products, research, and innovation.",
}

LABEL_COLORS = {
    "World":                "blue",
    "Sports":               "green",
    "Business":             "orange",
    "Science / Technology": "purple",
}

EXAMPLES = [
    "NASA discovers potential signs of water on Mars surface during recent rover mission.",
    "Federal Reserve raises interest rates by 25 basis points amid inflation concerns.",
    "Manchester United defeats Chelsea 3-1 in the Premier League opener at Old Trafford.",
    "United Nations Security Council convenes emergency session over Middle East tensions.",
    "Apple unveils new MacBook Pro with M3 chip featuring dramatically improved performance.",
    "Oil prices fall as OPEC nations fail to reach agreement on production cuts.",
    "Roger Federer announces retirement from professional tennis after 20-year career.",
    "European Parliament passes landmark digital privacy regulation affecting tech companies.",
]

# ============================================================
# STEP 3: Load Model
# ============================================================
print("Loading BERT model from Hugging Face...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)
print(f"Model loaded. Running on: {device}")

# ============================================================
# STEP 4: Prediction Function
# ============================================================
def classify(headline: str):
    """
    Classify a news headline into one of four AG News categories.

    Args:
        headline: raw news headline text

    Returns:
        tuple of (label_string, confidence_dict, description_string)
    """
    if not headline.strip():
        return "No input provided.", {}, "Please enter a news headline."

    # Tokenize
    inputs = tokenizer(
        headline,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(device)

    # Inference
    with torch.no_grad():
        outputs    = model(**inputs)
        logits     = outputs.logits
        probs      = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

    # Results
    pred_idx    = int(np.argmax(probs))
    pred_label  = LABELS[pred_idx]
    confidence  = float(probs[pred_idx]) * 100

    # Confidence dict for Gradio label component
    confidence_dict = {LABELS[i]: float(probs[i]) for i in range(len(LABELS))}

    # Summary text
    summary = (
        f"Category: {pred_label}\n"
        f"Confidence: {confidence:.1f}%\n\n"
        f"Description: {LABEL_DESCRIPTIONS[pred_label]}"
    )

    return pred_label, confidence_dict, summary


# ============================================================
# STEP 5: Batch Classification Function
# For the batch tab — takes multiple headlines at once
# ============================================================
def classify_batch(headlines_text: str):
    """Classify multiple headlines, one per line."""
    lines = [l.strip() for l in headlines_text.strip().split("\n") if l.strip()]
    if not lines:
        return "No headlines provided."

    results = []
    for line in lines:
        inputs = tokenizer(
            line,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            probs   = torch.softmax(outputs.logits, dim=-1).squeeze().cpu().numpy()

        pred_label  = LABELS[int(np.argmax(probs))]
        confidence  = float(np.max(probs)) * 100
        results.append(f"{pred_label:25s} ({confidence:5.1f}%)  |  {line}")

    header  = f"{'Category':25s} {'Conf.':10s}  |  Headline\n"
    header += "-" * 90 + "\n"
    return header + "\n".join(results)


# ============================================================
# STEP 6: Build Gradio Interface
# ============================================================
with gr.Blocks(
    title="News Topic Classifier",
    theme=gr.themes.Default(
        primary_hue="slate",
        font=gr.themes.GoogleFont("Inter")
    ),
    css="""
    body { background-color: #f8f9fa; }
    .gradio-container { max-width: 900px; margin: 0 auto; }
    #title { text-align: center; padding: 20px 0 8px 0; }
    #subtitle { text-align: center; color: #6b7280;
                font-size: 0.9em; margin-bottom: 24px; }
    .label-text { font-size: 1.1em; font-weight: 600; }
    footer { display: none !important; }
    """
) as demo:

    # Header
    gr.Markdown("# News Topic Classifier", elem_id="title")
    gr.Markdown(
        "BERT fine-tuned on the AG News dataset.  "
        "Classifies headlines into World, Sports, Business, or Science / Technology.",
        elem_id="subtitle"
    )

    # ── Tab 1: Single Classification ──
    with gr.Tab("Single Headline"):
        with gr.Row():
            with gr.Column(scale=2):
                input_text = gr.Textbox(
                    label="News Headline",
                    placeholder="Enter a news headline...",
                    lines=3,
                )
                classify_btn = gr.Button("Classify", variant="primary")

                gr.Examples(
                    examples=[[e] for e in EXAMPLES],
                    inputs=[input_text],
                    label="Example Headlines",
                )

            with gr.Column(scale=2):
                output_label = gr.Label(
                    label="Predicted Category",
                    num_top_classes=4,
                )
                output_summary = gr.Textbox(
                    label="Summary",
                    lines=5,
                    interactive=False,
                )

        classify_btn.click(
            fn=classify,
            inputs=[input_text],
            outputs=[gr.Textbox(visible=False), output_label, output_summary],
        )

        input_text.submit(
            fn=classify,
            inputs=[input_text],
            outputs=[gr.Textbox(visible=False), output_label, output_summary],
        )

    # ── Tab 2: Batch Classification ──
    with gr.Tab("Batch Classification"):
        gr.Markdown("Enter multiple headlines, one per line.")
        batch_input = gr.Textbox(
            label="Headlines (one per line)",
            placeholder=(
                "NASA discovers water on Mars.\n"
                "Manchester United wins the Premier League.\n"
                "Apple reports record quarterly earnings."
            ),
            lines=8,
        )
        batch_btn    = gr.Button("Classify All", variant="primary")
        batch_output = gr.Textbox(
            label="Results",
            lines=12,
            interactive=False,
        )
        batch_btn.click(
            fn=classify_batch,
            inputs=[batch_input],
            outputs=[batch_output],
        )

    # ── Tab 3: Model Information ──
    with gr.Tab("Model Information"):
        gr.Markdown("""
## About This Model

**Base model:** bert-base-uncased
**Fine-tuned on:** AG News dataset
**Model source:** fabriceyhc/bert-base-uncased-ag_news (Hugging Face Hub)

## AG News Categories

| Label | Description |
|-------|-------------|
| World | International politics, conflicts, diplomacy |
| Sports | Athletic competitions, events, teams |
| Business | Markets, finance, economics, trade |
| Science / Technology | Research, discovery, tech products |

## Dataset

The AG News corpus contains 120,000 training samples and 7,600 test samples
across four balanced topic categories, collected from over 2,000 news sources.

**Typical performance on the full test set:**
- Accuracy: ~94%
- F1 (weighted): ~0.94

## How It Works

1. The headline is tokenized using WordPiece tokenization.
2. A [CLS] token is prepended and the sequence is padded to 128 tokens.
3. BERT processes the full sequence through 12 transformer layers.
4. The [CLS] representation is passed to a linear classifier.
5. Softmax converts raw scores to probabilities across four classes.
        """)

    # Footer
    gr.Markdown(
        "<center style='color:#9ca3af; font-size:0.8em; margin-top:16px;'>"
        "BERT · AG News · Hugging Face Transformers · Gradio"
        "</center>"
    )

# ============================================================
# STEP 7: Launch
# ============================================================
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,          # set True to get a public Hugging Face URL
        show_error=True,
    )
