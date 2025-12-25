import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/tickets.csv")

# Combine Subject and Description
df["text"] = df["Subject"] + " " + df["Description"]

X = df["text"]
y = df["Category"]

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X_tfidf = vectorizer.fit_transform(X)

# Train model on full data
model = LogisticRegression(max_iter=1000)
model.fit(X_tfidf, y)

# Save model and vectorizer
with open("model/ticket_classifier.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and vectorizer saved successfully.")
