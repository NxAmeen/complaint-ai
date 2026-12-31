"""Step 6: group complaints by topic to spot problems nobody named yet."""
import os
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP


def main():
    data = pd.read_csv("data/train.csv")
    data = data.sample(min(len(data), 5000), random_state=42)
    texts = data["text"].tolist()
    embedder = SentenceTransformer(os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))
    vectors = embedder.encode(texts, show_progress_bar=True)
    # A fixed random_state gives the same topics every time
    umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)
    model = BERTopic(
        embedding_model=embedder, umap_model=umap, min_topic_size=30,
        vectorizer_model=CountVectorizer(stop_words="english"),
    )
    model.fit(texts, vectors)
    # Topic -1 holds complaints that fit no group
    topics = model.get_topic_info()[["Topic", "Count", "Name"]]
    topics.to_csv("results/topics.csv", index=False)
    print(topics.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
