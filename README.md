# Twitter Sentiment Analysis Using Machine Learning and NLP

## Project Overview
This project analyzes tweets and classifies their sentiment into three categories:

- Positive
- Negative
- Neutral

It uses Natural Language Processing (NLP) and Machine Learning techniques to process text and predict sentiment.

## Technologies Used
- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Dataset
The project uses the Twitter US Airline Sentiment dataset.

- Total original tweets: 14,640
- Duplicate records removed: 36
- Remaining records: 14,604
- Main columns: `text` and `airline_sentiment`

## Data Preprocessing
The text preprocessing steps include:

- Converting text to lowercase
- Removing URLs
- Removing user mentions
- Removing hashtag symbols
- Removing unnecessary characters
- Removing extra whitespace

## Machine Learning Model
The project uses:

- TF-IDF for text feature extraction
- Logistic Regression for sentiment classification
- 80% training data
- 20% testing data
- Balanced class weights to address class imbalance

## Model Performance
The balanced Logistic Regression model achieved:

### Evaluation Metrics

The model was evaluated using the following metrics:

- **Accuracy:** 76.58%
- **Precision:** Measures how many predicted sentiment labels were correct.
- **Recall:** Measures how many actual sentiment labels were identified correctly.
- **F1-Score:** Balances precision and recall.

### Confusion Matrix

The confusion matrix shows the comparison between actual and predicted sentiment classes.

![Confusion Matrix](confusion_matrix.png)

### Performance Comparison

The following graph compares Precision, Recall, and F1-Score across all three sentiment classes.

![Performance Comparison](performance_comparison.png)

## Application
A Streamlit web application allows users to enter a tweet and receive a predicted sentiment.

## How to Run the Project

1. Clone the repository:

   `git clone https://github.com/laraibzafar6307-dotcom/Twitter_Sentiment_Analysis.git`

2. Open the project folder.

3. Install dependencies:

   `pip install -r requirements.txt`

4. Run the application:

   `streamlit run app.py`

## Project Structure

- `Tweets.csv` – Original dataset
- `cleaned_tweets.csv` – Preprocessed dataset
- `Dataset-check.py` – Dataset inspection
- `preprocessing.py` – Text preprocessing
- `train_model.py` – Model training and evaluation
- `sentiment_model.pkl` – Trained machine learning model
- `app.py` – Streamlit application

## Project Objective
The objective is to demonstrate how NLP and Machine Learning can be used to understand and classify sentiment in social media text.

## Author
Laraib Zafar