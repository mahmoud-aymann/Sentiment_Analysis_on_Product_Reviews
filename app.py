"""
Flask app for Sentiment Analysis on Product Reviews.

Training happens in the Jupyter notebook.
The notebook saves the best model (TF-IDF + Logistic Regression)
to `models/best_model.joblib`, which this app loads.
"""
import os
import joblib
from flask import Flask, render_template, request, jsonify

from src.preprocessing import preprocess_text

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024  # 16KB max text

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.joblib')
_model_artifacts = None  # {'vectorizer': ..., 'classifier': ...}


def load_model():
    """
    Load model artifacts saved from the notebook.

    Expected format (dict):
      {
        'vectorizer': fitted TfidfVectorizer,
        'classifier': fitted LogisticRegression (best model)
      }
    """
    global _model_artifacts
    if _model_artifacts is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f'Model not found at {MODEL_PATH}. '
                f'Open the notebook and run the cell that saves best_model.joblib.'
            )
        _model_artifacts = joblib.load(MODEL_PATH)
    return _model_artifacts


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True, silent=True) or request.form
        text = (data.get('text') or data.get('review') or '').strip()
        if not text:
            return jsonify({
                'ok': False,
                'error': 'Please enter some text.',
                'sentiment': None,
            }), 400

        artifacts = load_model()

        cleaned = preprocess_text(text)
        vectorizer = artifacts['vectorizer']
        classifier = artifacts['classifier']

        X = vectorizer.transform([cleaned])
        pred = classifier.predict(X)[0]
        label = 'Positive' if pred == 1 else 'Negative'

        return jsonify({
            'ok': True,
            'sentiment': label,
            'sentiment_code': int(pred),
        })
    except FileNotFoundError as e:
        return jsonify({'ok': False, 'error': str(e), 'sentiment': None}), 503
    except Exception as e:
        return jsonify({'ok': False, 'error': str(e), 'sentiment': None}), 500


if __name__ == '__main__':
    try:
        load_model()
        print('Model loaded.')
    except FileNotFoundError as exc:
        print(str(exc))
    app.run(debug=True, host='0.0.0.0', port=5000)

