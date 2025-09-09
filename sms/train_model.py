import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib

# Sample dataset (replace with your own or use a full SMS Spam Collection dataset)
data = {
    "label": ["ham", "spam", "ham", "spam", "ham"],
    "text": [
        "Hey, how are you?",
        "You won a lottery! Claim now!",
        "Let's meet at 5",
        "Free entry in 2 lakh prize!!!",
        "See you tomorrow"
    ]
}
df = pd.DataFrame(data)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Vectorization and model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

model = MultinomialNB()
model.fit(X, y)

# Save the model and vectorizer
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

print("Model and vectorizer saved.")
