import pandas as pd
import os

# Path relative to your Task-4 folder
DATA_PATH = os.path.join('dataset', 'twitter_training.csv')

def load_data():
    """Loads the dataset and assigns proper column names."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"File not found at {DATA_PATH}")
    
    # The dataset has no headers, so we define them manually
    cols = ['TweetID', 'Entity', 'Sentiment', 'Tweet_Content']
    df = pd.read_csv(DATA_PATH, names=cols, header=None)
    
    print(f"Data Loaded. Shape: {df.shape}")
    print(df.head())
    return df

if __name__ == "__main__":
    df = load_data()