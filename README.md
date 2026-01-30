# Fake Review Detection & Product Category Classification

A deep learning project that uses **spaCy word vectors** and a **PyTorch feedforward neural network** to classify Amazon product reviews by category and detect fake (computer-generated) vs. genuine reviews.

## Overview

E-commerce platforms are flooded with fake reviews that mislead consumers. This project tackles two classification tasks on the same dataset:

- **Task 1** — Predict the **product category** (10 classes: Books, Electronics, Clothing, etc.) from review text
- **Task 2** — Detect whether a review is **fake (CG)** or **genuine (OR)**
- **Task 3** — Generate **word clouds** per category to visualize characteristic vocabulary

## Dataset

**Amazon Fake Reviews Dataset** — available on Kaggle  
[https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset)

- 40,432 reviews (20,216 genuine, 20,216 computer-generated)
- 10 product categories
- Features used: `text_` (review body), `label` (CG/OR), `category`

> The dataset is **not included** in this repository. Download it from Kaggle and place `fake_reviews_dataset.csv` inside a `data/` folder.

## Project Structure

```
Fake-Reviews-NLP/
├── fake_reviews_nlp.ipynb   # Main notebook
├── requirements.txt
├── .gitignore
└── data/                    # Not tracked — download from Kaggle
    └── fake_reviews_dataset.csv
```

## Key Results

| Task | Model | Metric |
|------|-------|--------|
| Product Category Classification | 2-layer MLP (300-d spaCy vectors) | ~85% train accuracy (200 epochs) |
| Fake vs Genuine Detection | 2-layer MLP (300-d spaCy vectors) | Binary classification |

## Concepts Covered

- Text preprocessing with **spaCy** (lemmatization, stop-word removal)
- **Word vector averaging** to create fixed-size document representations
- Feedforward neural network with **CrossEntropyLoss** in PyTorch
- Evaluation: Accuracy, Precision, Recall, F1-score, Confusion Matrix
- **Word cloud** visualization per product category

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

Open `fake_reviews_nlp.ipynb` and update the dataset path in cell 2 to point to your local `data/fake_reviews_dataset.csv`.
