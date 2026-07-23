# app/routes.py

from flask import Blueprint, render_template, request, flash, redirect, url_for
from app.utils import predict_fake_news

main = Blueprint("main", __name__)


@main.route("/")
def index():
    return render_template("index.html")


@main.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        news_text = (request.form.get("news_text") or "").strip()

        # Basic validation
        if not news_text:
            flash("Please enter some news text to analyze.", "danger")
            return redirect(url_for("main.predict"))

        if len(news_text) < 30:
            flash("Text is too short. Please enter at least 30 characters for better results.", "warning")
            return redirect(url_for("main.predict"))

        result = predict_fake_news(news_text)

        return render_template(
            "result.html",
            input_text=news_text,
            cleaned_text=result["cleaned_text"],
            prediction=result["label"],
            confidence=result["confidence"]
        )

    # GET request
    return render_template("prediction.html")
