"""A small copy of src/search.py for the free server: the same MiniLM model and the same answers, without PyTorch."""
import numpy as np
import onnxruntime
import pandas as pd
from tokenizers import Tokenizer


class Search:
    def __init__(self):
        self.model = onnxruntime.InferenceSession("models/model.onnx", providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file("models/tokenizer.json")
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(256)  # read at most 256 word pieces, like the full version
        self.vectors = np.load("models/vectors.npy")
        self.data = pd.read_csv("models/complaints.csv.gz", keep_default_na=False)

    def to_vector(self, text):
        words = self.tokenizer.encode(text)
        output = self.model.run(None, {
            "input_ids": np.array([words.ids], dtype=np.int64),
            "attention_mask": np.array([words.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([words.type_ids], dtype=np.int64),
        })[0]
        vector = output[0].mean(axis=0)          # the average of all word pieces
        return vector / np.linalg.norm(vector)   # make its length 1

    def find(self, text, number=5):
        # For vectors of length 1, multiplying them gives the cosine similarity
        scores = self.vectors @ self.to_vector(text)
        best = np.argsort(-scores)[:number]
        return [{"similarity": round(float(scores[i]), 2), **self.data.iloc[i].to_dict()} for i in best]
