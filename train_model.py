
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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

# Create Pipeline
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

# Evaluation
print("Model Training Completed Successfully!")

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))

print("\nModel Accuracy:")
print(accuracy_score(y_test, y_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
import joblib

joblib.dump(model, "sentiment_model.pkl")

print("\nModel Saved Successfully!")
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


