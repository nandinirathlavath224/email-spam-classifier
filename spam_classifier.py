# Import libraries
import pandas as pd
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


print("=" * 50)
print("      AI EMAIL SPAM CLASSIFIER")
print("=" * 50)

# Loading effect
print("\nLoading AI model...")
time.sleep(2)

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep required columns
data = data[['v1', 'v2']]

# Rename columns
data.columns = ['label', 'message']

# Convert labels into numbers
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Input and output
X = data['message']
y = data['label']

# Convert text into numbers
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAI Model Trained Successfully")
print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\n" + "=" * 50)

# User input
email = input("\nEnter Email Message: ")

print("\nAnalyzing message...")
time.sleep(2)

# Convert text into vector
email_vector = vectorizer.transform([email])

# Predict
prediction = model.predict(email_vector)

# Spam probability
probability = model.predict_proba(email_vector)

spam_score = probability[0][1] * 100

print("\n" + "=" * 50)
print("           ANALYSIS RESULT")
print("=" * 50)

# Output result
if prediction[0] == 1:
    print("\n⚠ SPAM EMAIL DETECTED")
    print(f"Spam Confidence Score: {spam_score:.2f}%")
    print("Reason: Suspicious promotional content detected")
else:
    print("\n✅ SAFE EMAIL")
    print(f"Safe Confidence Score: {100 - spam_score:.2f}%")
    print("Reason: Normal communication content")

print("\nThank you for using AI Spam Detector")
print("=" * 50)