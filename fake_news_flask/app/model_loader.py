# app/model_loader.py

import pickle
import os

# project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# model folder at root level
MODEL_DIR = os.path.join(BASE_DIR, "model")

with open(os.path.join(MODEL_DIR, "tfidf_vectorizer_svm.pkl"), "rb") as f:
    tfidf = pickle.load(f)

with open(os.path.join(MODEL_DIR, "svm_fake_news_model.pkl"), "rb") as f:
    svm_model = pickle.load(f)

print("✅ TF-IDF Vectorizer and SVM model loaded successfully")
