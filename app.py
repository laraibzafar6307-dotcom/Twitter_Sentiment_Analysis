
import streamlit as st
import joblib
import re

# Load Trained Model
model = joblib.load("sentiment_model.pkl")


# Text Cleaning Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z'\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Page Configuration
st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered"
)

# Application Interface
st.title("🐦 Twitter Sentiment Analysis")

st.write(
    "Analyze the sentiment of your tweet "
    "using Natural Language Processing and Machine Learning."
)

tweet = st.text_area("Enter your tweet here:")

if st.button("Analyze Sentiment"):

    if tweet.strip() == "":
        st.warning("Please enter a tweet first.")

    else:
        cleaned_tweet = clean_text(tweet)

        prediction = model.predict([cleaned_tweet])[0]

        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("Positive Sentiment 😊")

        elif prediction == "negative":
            st.error("Negative Sentiment 😞")

        else:
            st.info("Neutral Sentiment 😐")

