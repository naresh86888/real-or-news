# app/utils.py

import re
from app.model_loader import tfidf, svm_model


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_fake_news(news_text: str) -> dict:
    """
    Returns a dict with:
      - label: 'REAL' or 'FAKE'
      - cleaned_text
      - confidence (if available, else None)
    """
    cleaned_text = clean_text(news_text)
    text_tfidf = tfidf.transform([cleaned_text])

    pred = svm_model.predict(text_tfidf)[0]
    label_map = {0: "FAKE", 1: "REAL"}
    label = label_map.get(pred, "UNKNOWN")

    confidence = None
    # If SVM supports predict_proba (only if trained with probability=True)
    if hasattr(svm_model, "predict_proba"):
        probs = svm_model.predict_proba(text_tfidf)[0]
        # class order aligns with svm_model.classes_
        # find probability for predicted class
        pred_idx = list(svm_model.classes_).index(pred)
        confidence = float(probs[pred_idx])

    return {
        "label": label,
        "cleaned_text": cleaned_text,
        "confidence": confidence
    }
