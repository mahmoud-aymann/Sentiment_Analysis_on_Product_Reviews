# Sentiment Analysis on Product Reviews

Text classification project to predict **Positive** or **Negative** sentiment from Amazon product reviews.

Demo video (Flask app running):  
[Google Drive – Project Demo](https://drive.google.com/file/d/1eKYRxl1SeG_isloroRi33Ojw5iOMpMnm/view?usp=sharing)

---

## Project structure

```text
Task 1 Sentiment Analysis on Product Reviews/
├── Reviews.csv                      # (not in repo) Amazon reviews CSV downloaded from Kaggle
├── Sentiment_Analysis_Notebook.ipynb   # EDA, preprocessing, models, evaluation, save best model
├── app.py                           # Flask web app (loads best_model.joblib)
├── requirements.txt                 # Python dependencies
├── NOTEBOOK_GUIDE.md                # Detailed explanation of all notebook cells (in Arabic)
├── src/
│   ├── __init__.py
│   └── preprocessing.py             # Text preprocessing (NLTK, reusable function)
├── models/
│   └── best_model.joblib            # Saved TF‑IDF + Logistic Regression model (created from notebook)
├── templates/
│   ├── base.html                    # Sentiment analysis layout
│   └── index.html                   # Sentiment form + result UI
└── static/
    └── style.css                    # Dark modern UI styles
```

> Note: `models/best_model.joblib` is generated from the notebook (see below).  
> The folder will be created automatically the first time you save the model.

---

## Setup

```bash
cd "Task 1 Sentiment Analysis on Product Reviews"
pip install -r requirements.txt
```

The project assumes Python 3.10+ and a virtual environment (optional but recommended).

---

## Dataset

The dataset is **not included** in this repository.  
Use any Amazon product reviews dataset from Kaggle, for example:

- Search Kaggle for **"Amazon Fine Food Reviews"** or a similar Amazon reviews CSV.

After downloading:

1. Save the main CSV as `Reviews.csv`.
2. Place `Reviews.csv` in the project root (same folder as the notebook and `app.py`).
3. Run the notebook – it will load `Reviews.csv` directly.

---

## 1. Train and save the best model (in the notebook)

1. Open `Sentiment_Analysis_Notebook.ipynb` in Jupyter / VS Code / Colab.
2. Run all cells up to the **model training and evaluation** section
   (Logistic Regression + Naive Bayes with TF‑IDF / CountVectorizer).
3. Run the **last cell** which saves the best model:

   ```python
   import os
   import joblib

   os.makedirs('models', exist_ok=True)

   best_model = {
       'vectorizer': tfidf,
       'classifier': lr_tfidf,
   }

   joblib.dump(best_model, 'models/best_model.joblib')
   print('Saved best model to models/best_model.joblib')
   ```

This produces `models/best_model.joblib` used by the Flask app.

---

## 2. Run the Flask web app

From the project root:

```bash
python app.py
```

Then open in your browser:

- `http://127.0.0.1:5000` (or the host/port shown in the console).

Features of the UI:

- Textarea to paste or type a product review.
- **Analyze sentiment** button.
- Result card showing **Positive** (green) or **Negative** (red) only.

---

## Modeling pipeline

- **Preprocessing**
  - Lowercasing
  - Remove non‑letters (keep only A–Z)
  - Remove extra spaces
  - Tokenization and English stopwords removal (NLTK)

- **Vectorization**
  - `TfidfVectorizer`
  - `max_features=5000`
  - `ngram_range=(1, 2)` – unigrams + bigrams

- **Classifiers**
  - Logistic Regression (TF‑IDF) – used as the **deployed model**
  - Naive Bayes (TF‑IDF and CountVectorizer) – for comparison in the notebook

Evaluation in the notebook includes:

- Accuracy comparison table
- Classification report (precision, recall, F1‑score)
- Confusion matrices
- Top positive / negative words and frequency visualizations

---

## Tech stack

- **Python**: 3.10+
- **Data / NLP**: Pandas, NumPy, NLTK
- **Machine learning**: Scikit‑learn (TF‑IDF, CountVectorizer, Logistic Regression, Naive Bayes)
- **Visualization**: Matplotlib, Seaborn
- **Web app**: Flask, HTML, CSS, vanilla JavaScript

---

## How to use this repo

1. Clone the repository.
2. Download an Amazon reviews CSV from Kaggle and save it as `Reviews.csv` in the root.
3. Install dependencies with `pip install -r requirements.txt`.
4. Run the notebook to train and save the model.
5. Start `app.py` and open the browser to interact with the sentiment analysis UI.

