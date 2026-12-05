
import pandas as pd

data = pd.read_csv("Tweets.csv")

print("Missing Values:")
print(data.isnull().sum())

print("\nDuplicate Rows:")
print(data.duplicated().sum())

print("\nMissing Tweet Text:")
print(data["text"].isnull().sum())

print("\nMissing Sentiment:")
print(data["airline_sentiment"].isnull().sum())


