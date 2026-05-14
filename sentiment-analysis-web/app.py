import os

script_dir = os.path.dirname(os.path.abspath(__file__))

from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import plotly.express as px
import io
import base64
import joblib


app = Flask(__name__, template_folder=os.path.join(script_dir, 'templates'), static_folder=os.path.join(script_dir, 'static'))
app.config['UPLOAD_FOLDER'] = os.path.join(script_dir, 'dataset')

# Load sample data
df = pd.read_csv(os.path.join(script_dir, 'dataset', 'tweets.csv'))

# Simple preprocessing without NLTK
def preprocess_text(text):
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Tokenize (simple split)
    tokens = text.lower().split()
    # Remove stop words (simple list)
    stop_words = set(['i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"])
    tokens = [word for word in tokens if word not in stop_words]
    # Simple lemmatization (just lower, no change)
    tokens = [word.lower() for word in tokens]
    return ' '.join(tokens), tokens

# Train models
X = df['text']
y = df['sentiment']

# Preprocess all
X_processed = [preprocess_text(text)[0] for text in X]

# TF-IDF
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X_processed)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

# Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

# Logistic Regression
lr_model = LogisticRegression()
lr_model.fit(X_train, y_train)

# Save models
joblib.dump(nb_model, os.path.join(script_dir, 'models', 'nb_model.pkl'))
joblib.dump(lr_model, os.path.join(script_dir, 'models', 'lr_model.pkl'))
joblib.dump(vectorizer, os.path.join(script_dir, 'models', 'vectorizer.pkl'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/input', methods=['GET', 'POST'])
def input_data():
    if request.method == 'POST':
        text = request.form['text']
        # Process
        cleaned, tokens = preprocess_text(text)
        # TF-IDF
        vectorizer = joblib.load(os.path.join(script_dir, 'models', 'vectorizer.pkl'))
        tfidf = vectorizer.transform([cleaned])
        # Predict with NB
        nb_model = joblib.load(os.path.join(script_dir, 'models', 'nb_model.pkl'))
        pred_nb = nb_model.predict(tfidf)[0]
        # Predict with LR
        lr_model = joblib.load(os.path.join(script_dir, 'models', 'lr_model.pkl'))
        pred_lr = lr_model.predict(tfidf)[0]
        return render_template('results.html', original=text, cleaned=cleaned, tokens=tokens, pred_nb=pred_nb, pred_lr=pred_lr)
    return render_template('input.html')

@app.route('/dashboard')
def dashboard():
    # Simple dashboard
    sentiments = df['sentiment'].value_counts()
    return render_template('dashboard.html', sentiments=sentiments.to_dict())

if __name__ == '__main__':
    app.run(debug=True)