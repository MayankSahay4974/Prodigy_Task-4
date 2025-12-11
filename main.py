import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = os.path.join('dataset', 'twitter_training.csv')

def load_data():
    cols = ['TweetID', 'Entity', 'Sentiment', 'Tweet_Content']
    df = pd.read_csv(DATA_PATH, names=cols, header=None)
    return df

def clean_data(df):
    # Drop missing values and duplicates
    df = df.dropna(subset=['Tweet_Content'])
    df = df.drop_duplicates()
    return df

def train_model(df):
    # Prepare Data
    X = df['Tweet_Content']
    y = df['Sentiment']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Vectorization (Convert text to numbers)
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Model Training (Naive Bayes is fast and good for text)
    print("Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Validation
    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    
    print(f"--- Model Accuracy: {acc:.4f} ---")
    print(classification_report(y_test, preds))

if __name__ == "__main__":
    print("Loading...")
    df = load_data()
    
    print("Cleaning...")
    df_clean = clean_data(df)
    
    train_model(df_clean)