"""Step 5: build the search for similar past complaints (the R in RAG)."""
import os
import chromadb
from sentence_transformers import SentenceTransformer

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
ROWS = 10000


def open_store():
    return chromadb.PersistentClient(path="models/chroma")


def build():
    import pandas as pd

    data = pd.read_csv("data/train.csv")
    data = data.sample(min(len(data), ROWS), random_state=42)
    embedder = SentenceTransformer(EMBED_MODEL)
    # Similar meanings get similar numbers
    vectors = embedder.encode(data["text"].tolist(), show_progress_bar=True)

    store = open_store()
    # Start fresh, so running this twice does not mix old and new data
    if "complaints" in [c.name for c in store.list_collections()]:
        store.delete_collection("complaints")
    collection = store.create_collection("complaints", metadata={"hnsw:space": "cosine"})
    # Add 1,000 at a time
    for start in range(0, len(data), 1000):
        part = data.iloc[start:start + 1000]
        collection.add(
            ids=[str(i) for i in range(start, start + len(part))],
            embeddings=vectors[start:start + 1000].tolist(),
            documents=part["text"].tolist(),
            metadatas=part[["product", "issue", "outcome"]].to_dict("records"),
        )
    print("Stored complaints:", collection.count())


class Search:
    def __init__(self):
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.collection = open_store().get_collection("complaints")

    def find(self, text, number=5):
        vector = self.embedder.encode([text]).tolist()
        found = self.collection.query(query_embeddings=vector, n_results=number)
        answers = []
        for document, info, distance in zip(
            found["documents"][0], found["metadatas"][0], found["distances"][0]
        ):
            # distance 0 means the same, so 1 - distance is the similarity
            answers.append({"text": document, "similarity": round(1 - distance, 2), **info})
        return answers


if __name__ == "__main__":
    build()
