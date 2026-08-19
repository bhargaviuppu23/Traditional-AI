from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training data
messages = [
    "won a free lottery",
    "meeting in 10am",
    "claim your prize now",
    "project deadline is tomorrow",
    "you have been selected for a gift card"
]

# Labels: spam or not spam
labels = ["spam", "not spam", "spam", "not spam", "spam"]

# Convert text into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

# Create and train the model
model = MultinomialNB()
model.fit(X, labels)

# New message to classify
new_message = "project deadline is tomorrow"

# Convert new message into numbers
new_message_vectorized = vectorizer.transform([new_message])

# Predict
prediction = model.predict(new_message_vectorized)

print(prediction[0])