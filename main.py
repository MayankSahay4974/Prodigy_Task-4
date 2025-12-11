import pandas as pd
import os

DATA_PATH = os.path.join('dataset', 'twitter_training.csv')

def load_data():
    cols = ['TweetID', 'Entity', 'Sentiment', 'Tweet_Content']
    df = pd.read_csv(DATA_PATH, names=cols, header=None)
    return df

def clean_data(df):
    """Removes nulls and duplicates."""
    initial_count = len(df)
    
    # Drop rows where the Tweet Content is missing
    df = df.dropna(subset=['Tweet_Content'])
    
    # Drop duplicate rows (if any)
    df = df.drop_duplicates()
    
    print(f"Cleaning Complete. Dropped {initial_count - len(df)} rows.")
    print(f"Sentiment distribution:\n{df['Sentiment'].value_counts()}")
    return df

if __name__ == "__main__":
    df = load_data()
    df_clean = clean_data(df)