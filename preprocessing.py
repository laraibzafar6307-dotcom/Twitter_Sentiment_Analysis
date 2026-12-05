
import pandas as pd
import re

# Load Dataset
data = pd.read_csv("Tweets.csv")

# Remove Duplicate Rows
data = data.drop_duplicates()

# Keep Only Required Columns
data = data[["text", "airline_sentiment"]]

# Function to Clean Tweets
def clean_tweet(tweet):

    tweet = tweet.lower()

    # Remove URLs
    tweet = re.sub(r"http\S+|www\S+", "", tweet)

    # Remove Mentions
    tweet = re.sub(r"@\w+", "", tweet)

    # Remove hashtag symbol but keep the word
    tweet = tweet.replace("#", "")

    # Remove unnecessary symbols
    tweet = re.sub(r"[^a-zA-Z\s']", " ", tweet)

    # Remove extra spaces
    tweet = re.sub(r"\s+", " ", tweet).strip()

    return tweet

# Apply Cleaning
data["clean_text"] = data["text"].apply(clean_tweet)

# Save Cleaned Dataset
data.to_csv("cleaned_tweets.csv", index=False)

print("Preprocessing Completed Successfully!")

print("\nTotal Rows After Removing Duplicates:")
print(data.shape[0])

print("\nFirst 5 Cleaned Tweets:")
print(data[["text", "clean_text", "airline_sentiment"]].head())

print("\nCleaned Dataset Saved Successfully!")
