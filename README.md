# 😊 Twitter Sentiment Analysis using NLP

Multi-class sentiment classifier (Positive/Neutral/Negative) using TF-IDF + Logistic Regression. Achieves 94%+ accuracy.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=flat-square&logo=streamlit)
![Accuracy](https://img.shields.io/badge/Accuracy-94%25-brightgreen?style=flat-square)

## 🚀 Run the App
```bash
git clone https://github.com/Mohammadmubashir123/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Batch CSV Inputs

The Streamlit batch mode accepts CSV files with common tweet text columns such
as `tweet`, `tweet_text`, `text`, `content`, `full_text`, `message`, or `body`.
This makes reviewed Twitter/X exports, including TweetClaw export CSV files,
usable without renaming columns first.

## 📂 Structure
```
sentiment-analysis/
├── app.py                       ← Streamlit app (single + batch)
├── sentiment_analysis.ipynb     ← Full ML notebook
├── tweets_data.csv              ← Sample dataset (1000 tweets)
├── requirements.txt
└── README.md
```
*Built by Muhammad Mubashir*
