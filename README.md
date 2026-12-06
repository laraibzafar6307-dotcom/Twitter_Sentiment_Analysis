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
- Regularization parameter (C): 3.0
- Class weights: None

## Model Performance

The final Logistic Regression model achieved **80.21% accuracy** on the test dataset.

### Evaluation Metrics

| Sentiment | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 83% | 93% | 88% |
| Neutral | 68% | 55% | 61% |
| Positive | 83% | 61% | 70% |

Overall evaluation:

- **Accuracy:** 80.21%
- **Macro Precision:** 78%
- **Macro Recall:** 70%
- **Macro F1-Score:** 73%

Precision measures how many predicted sentiment labels were correct.

Recall measures how many actual sentiment labels were identified correctly.

F1-Score balances precision and recall.

**Model Limitation:** The model performs better at identifying negative sentiment than neutral and positive sentiment. Neutral recall is 55%, indicating that some neutral tweets are still classified incorrectly.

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