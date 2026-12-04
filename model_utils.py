# model_utils.py
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pandas as pd
import re

def clean_text(text):
    text = re.sub(r'\s+', ' ', str(text)).strip()
    return text

class BookRecommender:
    def __init__(self, data_path="books.csv", model_name="all-MiniLM-L6-v2"):
        self.df = pd.read_csv(data_path)
        self.df["summary"] = self.df["summary"].apply(clean_text)
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(self.df["summary"].tolist(), show_progress_bar=False, convert_to_numpy=True)
        self.nn = NearestNeighbors(n_neighbors=6, metric="cosine")
        self.nn.fit(self.embeddings)

    def recommend(self, text, top_k=5):
        query_emb = self.model.encode([text], convert_to_numpy=True)
        dist, idxs = self.nn.kneighbors(query_emb, n_neighbors=top_k)
        idxs = idxs[0]
        sims = 1 - dist[0]
        results = []
        for i, score in zip(idxs, sims):
            row = self.df.iloc[i]
            results.append({
                "title": row["title"],
                "author": row["author"],
                "summary": row["summary"],
                "similarity": round(float(score), 2)
            })
        return results
