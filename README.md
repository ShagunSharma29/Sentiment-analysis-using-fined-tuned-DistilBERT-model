# Sentiment Analysis using Fine-tuned DistilBERT

A transformer-based sentiment classifier that reads short, noisy social-media text and labels it **Negative**, **Neutral** or **Positive**, served through a small Flask web app for real-time predictions.

Built as the M.Sc. Mathematics & Data Science capstone project *"Sentiment Analysis in Business Analytics"* at Harcourt Butler Technical University, Kanpur (2024 – 2025).

**Authors:** Kareena Yadav · Shagun Sharma
**Supervisors:** Dr. Udaya Pratap Singh · Dr. Abhinava Srivastav (Department of Mathematics, HBTU)

---

## Why it matters

Customers talk about brands on social media every day. A model that can sort that text by sentiment lets a business monitor brand reputation, spot complaints early and gauge customer satisfaction in real time, without reading every post by hand.

## Results

Evaluated on **1,500 held-out tweets** (`test_data_for_evaluation.csv`):

| Metric | Score |
|---|---|
| **Accuracy** | **85.20%** |
| Macro precision | 0.858 |
| Macro recall | 0.851 |
| Macro F1 | 0.854 |

Per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.876 | 0.839 | 0.857 | 422 |
| Neutral | 0.818 | 0.856 | 0.837 | 626 |
| Positive | 0.880 | 0.858 | 0.869 | 452 |

Confusion matrix (rows = actual, columns = predicted):

|  | Negative | Neutral | Positive |
|---|---|---|---|
| **Negative** | 354 | 59 | 9 |
| **Neutral** | 46 | 536 | 44 |
| **Positive** | 4 | 60 | 388 |

The model almost never confuses positive with negative (13 of 874 cases). Most errors sit between neutral and the other two classes, which is expected for subtle or mixed wording.

Example predictions from the trained model:

| Input | Prediction |
|---|---|
| "i like ml" | Positive |
| "The decision has been made based on the available information." | Neutral |
| "i hate ml" | Negative |

## How it works

1. **Data cleaning and features** (`preprocessing.ipynb`):
   - lowercasing, removing URLs, punctuation, numbers, symbols and emojis, and trimming extra spaces
   - text features with NLTK: text length, simple positive/negative word scores, proper-noun count, adjective/verb/noun ratios and a negation flag
2. **Fine-tuning** (`Final_project_code.ipynb`):
   - `distilbert-base-uncased` with a 3-class classification head
   - 90 / 10 train–validation split (`random_state=42`), max sequence length 64
   - Hugging Face `Trainer`: 3 epochs, batch size 4, mixed precision (FP16), gradient checkpointing
   - trained on a GPU in Google Colab
3. **Evaluation** (`evaluation_metrices.ipynb`): accuracy, classification report and confusion matrix with scikit-learn on the held-out test set.
4. **Deployment** (`app.py`): a Flask app with a text box. Type a sentence and it returns the predicted sentiment.

DistilBERT was chosen because it keeps most of BERT's accuracy while being smaller and faster, so it can be fine-tuned and served without high-end hardware.

## Tech stack

Python · PyTorch · Hugging Face Transformers · DistilBERT · scikit-learn · pandas · NLTK · Flask

## Repository structure

```
├── raw_data/                      # original train / test tweet files
├── preprocessing.ipynb            # cleaning and feature engineering
├── df.csv                         # cleaned training data (~31k tweets)
├── Final_project_code.ipynb       # fine-tuning DistilBERT and saving the model
├── evaluation_metrices.ipynb      # metrics on the held-out test set
├── test_data_for_evaluation.csv   # 1,500 held-out tweets
├── app.py                         # Flask web app
├── templates/index.html           # web page
├── static/styles.css              # page styles
└── requirements.txt
```

## Run it yourself

The trained model (about 270 MB) is **not stored in this repository**, so you first create it by running the training notebook.

1. **Train the model.** Open `Final_project_code.ipynb` in Google Colab (GPU runtime), upload `df.csv` and run all cells. It saves the model to a `sentiment_model/` folder and downloads it as `sentiment_model.zip`.
2. **Set up the app.** Clone this repository, unzip the model into a `sentiment_model/` folder in the project root, then install the dependencies:
   ```bash
   python -m venv venv
   venv\Scripts\activate        # macOS / Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Point the app to the model.** In `app.py`, change `model_path` to:
   ```python
   model_path = "sentiment_model"
   ```
4. **Start the app:**
   ```bash
   python app.py
   ```
   Then open http://127.0.0.1:5000 and enter any sentence.

## Data

The tweets come from a public, auto-labelled Twitter sentiment dataset (negative / neutral / positive) used widely for research and learning.

## Future scope

- Finer sentiment levels (for example "very positive") and emotion detection
- Better handling of sarcasm and mixed sentiment
- Domain-specific fine-tuning on product reviews or customer-support data
- Multilingual support, including Hindi and code-mixed text

---

This repository is a fork of [kareena15/Sentiment-analysis-using-fined-tuned-DistilBERT-model](https://github.com/kareena15/Sentiment-analysis-using-fined-tuned-DistilBERT-model), the joint capstone project of Kareena Yadav and Shagun Sharma.
