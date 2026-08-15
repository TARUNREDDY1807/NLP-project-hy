# Social Media Sentiment Analysis Web App

A modern, Flask-based web application for analyzing sentiments in social media texts using Natural Language Processing with an enhanced dark UI.

## Features

- 🎨 **Modern Dark UI**: Sleek dark theme with gradient accents and smooth animations
- ✨ **Text preprocessing**: Tokenization, stop-word removal
- 📊 **TF-IDF feature extraction**: Advanced text vectorization
- 🤖 **Sentiment classification**: Naive Bayes and Logistic Regression models
- 📈 **Interactive Dashboard**: Real-time visualizations with Plotly charts
- 📱 **Responsive Design**: Mobile-friendly Bootstrap-based UI
- ⚡ **Sample Text Suggestions**: Quick-start examples on input page

## Installation

1. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Run the application:
   ```
   python app.py
   ```

3. Open http://127.0.0.1:5000/ in your browser.

## Project Structure

- `app.py`: Main Flask application
- `templates/`: HTML templates (index, input, results, dashboard)
- `static/css/style.css`: Custom modern styling
- `models/`: Trained ML models
- `dataset/`: Sample dataset

## Technologies

- Python
- Flask
- NLTK
- Scikit-learn
- Pandas
- Matplotlib
- Plotly
- Bootstrap
