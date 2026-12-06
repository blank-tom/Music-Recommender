import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

class LyricNLPProcessor:
    
    def __init__(self, max_tfidf_features: int = 10):
        self.max_tfidf_features = max_tfidf_features
        
        # Initialize TF-IDF Vectorizer with English stop-word filtering
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_tfidf_features, 
            stop_words="english"
        )

    def process_sentiment_scores(self, sentiment_series: pd.Series) -> np.ndarray:
        # Convert values to float and fill missing/NaN values with 0.0
        clean_scores = pd.to_numeric(sentiment_series, errors="coerce").fillna(0.0)
        return clean_scores.to_numpy().reshape(-1, 1)

    def fit_transform_tfidf(self, raw_lyrics_series: pd.Series) -> np.ndarray:
        # Replace NaN or missing text entries with an empty string
        clean_text = raw_lyrics_series.fillna("").astype(str)
        
        # Fit vectorizer and convert scipy sparse matrix into a dense NumPy array
        tfidf_sparse = self.tfidf_vectorizer.fit_transform(clean_text)
        return tfidf_sparse.toarray() # type: ignore
