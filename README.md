"""
Email Spam Classifier
- Loads labeled email dataset
- Preprocesses text (cleaning, tokenization, lemmatization)
- Extracts features using TF-IDF
- Trains a Naive Bayes classifier
- Evaluates model performance
- Saves model for future use
"""

# Required Libraries
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, 
                           recall_score, f1_score, 
                           confusion_matrix, classification_report)
import joblib

# Download NLTK resources (run once)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

# 1. Text Preprocessing Function
def preprocess_email(email):
    """Clean and prepare email text"""
    # Convert to lowercase
    email = email.lower()
    # Remove special characters and numbers
    email = re.sub(r'[^a-zA-Z\s]', '', email)
    # Tokenize
    words = nltk.word_tokenize(email)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in words]
    return ' '.join(words)

# 2. Load and Prepare Data
print("Loading dataset...")
data = pd.read_csv('data/emails.csv')  # Ensure you have this file
data['processed_text'] = data['text'].apply(preprocess_email)

# 3. Feature Extraction
print("Creating features...")
tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(data['processed_text'])
y = data['label'].map({'ham': 0, 'spam': 1})  # Convert to numerical labels

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Model Training
print("Training model...")
model = MultinomialNB()
model.fit(X_train, y_train)

# 6. Evaluation
print("\nEvaluating model performance:")
y_pred = model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Save Model
print("\nSaving model...")
joblib.dump({
    'model': model,
    'vectorizer': tfidf
}, 'models/spam_classifier.pkl')

# 8. Example Usage
test_emails = [
    "WINNER!! You've been selected for a free vacation!",
    "Hi Mark, I'll send you the report by EOD",
    "URGENT: Your bank account needs verification"
]

print("\nTesting predictions:")
for email in test_emails:
    processed = preprocess_email(email)
    vector = tfidf.transform([processed])
    prediction = model.predict(vector)[0]
    proba = model.predict_proba(vector)[0][1]
    print(f"\nEmail: {email[:50]}...")
    print(f"Prediction: {'SPAM' if prediction == 1 else 'HAM'}")
    print(f"Spam Probability: {proba:.4f}")
