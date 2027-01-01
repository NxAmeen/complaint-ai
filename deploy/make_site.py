"""Make the folder deploy/site, with only what the free server needs. Run: python -m deploy.make_site"""
import os
import shutil
import numpy as np
import pandas as pd
from src.search import open_store

SITE = "deploy/site/"
FILES = {
    "api/main.py": "main.py",
    "frontend/index.html": "frontend/index.html",
    "deploy/search_light.py": "src/search.py",  # the light search takes the place of the full one
    "deploy/get_model.py": "get_model.py",
    "deploy/pyproject.toml": "pyproject.toml",
    "models/model.joblib": "models/model.joblib",
    "models/tfidf.joblib": "models/tfidf.joblib",
    "models/urgency.joblib": "models/urgency.joblib",
}
for name in ["__init__", "clean_data", "download_data", "predict", "reply", "teams", "urgency"]:
    FILES[f"src/{name}.py"] = f"src/{name}.py"


def main():
    for old, new in FILES.items():
        os.makedirs(os.path.dirname(SITE + new), exist_ok=True)
        shutil.copy(old, SITE + new)
    # Copy the 10,000 complaints and their vectors out of ChromaDB into two simple files
    found = open_store().get_collection("complaints").get(include=["embeddings", "documents", "metadatas"])
    vectors = np.array(found["embeddings"], dtype=np.float32)
    np.save(SITE + "models/vectors.npy", vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    data = pd.DataFrame(found["metadatas"])
    data["text"] = found["documents"]
    data.to_csv(SITE + "models/complaints.csv.gz", index=False)
    print("Made", SITE, "with", len(data), "complaints")


if __name__ == "__main__":
    main()
