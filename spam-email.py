from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# training dataset
emails = [
    "Congratulations you won a free lottery",
    "Get free money now",
    "Win cash prize click here",
    "Meeting schedule for tomorrow",
    "Project discussion with team",
    "Let's have lunch tomorrow"
]

labels = ["spam", "spam", "spam", "ham", "ham", "ham"]

# convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# train model
model = MultinomialNB()
model.fit(X, labels)

# test email
test_email = ["Win money now"]

# convert test email
test_vector = vectorizer.transform(test_email)

# prediction
prediction = model.predict(test_vector)

print("Email:", test_email[0])
print("Prediction:", prediction[0])