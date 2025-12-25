import pickle

# Load vectorizer and model
with open("model/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("model/ticket_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# New support ticket (example)
new_ticket = "I was charged extra for my subscription and need refund"

# Convert text to TF-IDF
new_ticket_tfidf = vectorizer.transform([new_ticket])

# Predict category
prediction = model.predict(new_ticket_tfidf)

print("Ticket:", new_ticket)
print("Predicted Category:", prediction[0])
