
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load Dataset
data = pd.read_csv("cleaned_tweets.csv")

X = data["clean_text"]
y = data["airline_sentiment"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Machine Learning Pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000)),
    ("classifier", LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced"
    ))
])

# Train Model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model Evaluation
print("Model Training Completed Successfully!")

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["negative", "neutral", "positive"]
)

print("\nConfusion Matrix:")
print(cm)

# Confusion Matrix Visualization
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Neutral", "Positive"],
    yticklabels=["Negative", "Neutral", "Positive"]
)

plt.title("Twitter Sentiment Analysis - Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()

# Save Trained Model
joblib.dump(model, "sentiment_model.pkl")

print("\nModel Saved Successfully!")

# Test Sample Tweets
test_tweets = [
    "My flight is scheduled for 8 PM tonight.",
    "The flight was on time.",
    "I am very happy with the airline service.",
    "The airline service was terrible."
]

print("\nTesting Sample Tweets:")

for tweet in test_tweets:
    result = model.predict([tweet])[0]
    print("Tweet:", tweet)
    print("Prediction:", result)
    print()



