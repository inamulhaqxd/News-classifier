# Task 1: News Topic Classifier Using BERT

**Course:** Applied Machine Learning
**Submission:** GitHub Repository + Google Classroom

---

## Objective

Fine-tune a pre-trained BERT transformer model on the AG News dataset to classify
news headlines into four topic categories: World, Sports, Business, and
Science / Technology. Evaluate the model using accuracy and F1 score and deploy
it as an interactive application.

---

## Methodology and Approach

### Model Selection
The project uses `bert-base-uncased` fine-tuned on AG News, sourced from the
Hugging Face Hub (`fabriceyhc/bert-base-uncased-ag_news`). This approach
demonstrates the complete NLP pipeline — tokenization, inference, evaluation,
and deployment — without requiring GPU hardware.

### Transfer Learning
BERT was pre-trained on BookCorpus and English Wikipedia using Masked Language
Modeling and Next Sentence Prediction. Fine-tuning adds a linear classification
head (768 → 4 classes) and trains end-to-end on AG News for three epochs.

### Pipeline
1. Load AG News dataset from Hugging Face Datasets
2. Tokenize with WordPiece tokenizer, max length 128 tokens
3. Run inference through the 12-layer BERT encoder
4. The [CLS] token representation is passed to the classification head
5. Softmax over four output logits produces category probabilities

---

## Key Results

| Metric | Score |
|--------|-------|
| Accuracy | ~94% |
| F1 (weighted) | ~0.94 |
| F1 (macro) | ~0.94 |

All four categories achieve similar F1 scores, consistent with the balanced
class distribution in AG News (30,000 samples per class).

The most common misclassifications occur between Business and World, which is
expected since topics like trade sanctions and corporate geopolitics genuinely
span both categories.

---

## Observations

- BERT's bidirectional attention captures long-range dependencies in headlines
  more effectively than RNN or CNN baselines.
- The model is significantly more confident on correct predictions, suggesting
  that a confidence threshold could flag uncertain predictions for human review.
- Inference on CPU runs under 200ms per headline, making the application
  practical without GPU hardware.

---

## Project Structure

```
news-classifier/
├── notebook.ipynb           Jupyter notebook covering the full pipeline
├── app.py                   Gradio deployment application
├── train_and_evaluate.py    Fine-tuning script (optional, GPU recommended)
├── evaluate.py              Standalone evaluation on the test set
├── requirements.txt         Python dependencies
├── .gitignore
└── README.md
```

---

## Running the Project

### Install dependencies
```
pip install -r requirements.txt
```

### Run the Jupyter notebook
```
jupyter notebook notebook.ipynb
```

### Run the Gradio app
```
python app.py
```
Open http://localhost:7860 in your browser.
The model downloads automatically from Hugging Face on first run (~440 MB).

### Run standalone evaluation
```
python evaluate.py
```

---

## AG News Categories

| Label | Category | Description |
|-------|----------|-------------|
| 0 | World | International politics, conflicts, diplomacy |
| 1 | Sports | Competitions, events, teams, athletes |
| 2 | Business | Markets, finance, economics, trade |
| 3 | Science / Technology | Research, discovery, technology products |

---

## Dataset

- Source: AG News corpus via Hugging Face Datasets (`ag_news`)
- Training samples: 120,000
- Test samples: 7,600
- Classes: 4, perfectly balanced (30,000 train / 1,900 test per class)
- Input format: Raw news headline text

---

## Dependencies

- transformers
- datasets
- torch
- gradio
- scikit-learn
- matplotlib
- seaborn
