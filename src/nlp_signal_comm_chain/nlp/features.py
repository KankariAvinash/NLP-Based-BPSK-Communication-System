"""NLP feature extraction (TF-IDF)."""

from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

def build_tfidf_features(
    corpus: List[str],
    max_features: int = 500,
) -> Tuple[TfidfVectorizer, np.ndarray]:
    """Build TF-IDF features for a corpus of documents.

    Returns the fitted vectorizer and the feature matrix.
    """
    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(corpus)
    return vectorizer, X.toarray()
