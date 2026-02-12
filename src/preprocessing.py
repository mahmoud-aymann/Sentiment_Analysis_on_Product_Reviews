"""
Text preprocessing for sentiment analysis.
Reusable in both training notebook and Flask app.
"""
import re
from sklearn.base import BaseEstimator, TransformerMixin


def get_stopwords():
    """Lazy load NLTK stopwords (avoids import at module level)."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words('english'))
    except Exception:
        return set()


def preprocess_text(text: str, stop_words: set = None) -> str:
    """
    Clean and normalize text: lowercase, remove non-letters, remove stopwords.
    """
    if text is None or not isinstance(text, str):
        return ''
    text = text.lower().strip()
    text = re.sub(r'[^a-zA-Z\\s]', ' ', text)
    text = re.sub(r'\\s+', ' ', text).strip()
    if not text:
        return ''
    if stop_words is None:
        stop_words = get_stopwords()
    try:
        from nltk.tokenize import word_tokenize
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words and len(w) > 1]
    return ' '.join(tokens)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer for text preprocessing.
    Use in Pipeline before TfidfVectorizer.
    """

    def __init__(self):
        self._stop_words = None

    def fit(self, X, y=None):
        self._stop_words = get_stopwords()
        return self

    def transform(self, X):
        return [preprocess_text(t, self._stop_words) for t in X]

