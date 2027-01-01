"""Train a small model that says if a complaint is urgent: python -m src.train_urgency
The labels were made by an AI (Claude), not a person."""
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from src.urgency import check, is_urgent

PATH = "models/urgency.joblib"


def make_model():
    return make_pipeline(
        # Turn words and word pairs into numbers
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        # "balanced" gives the fewer urgent complaints the same importance as the others
        LogisticRegression(alpha=0.1, class_weight="balanced", max_iter=2000),
    )


def read(name, row):
    """Join the saved labels with the complaint texts. `row` is the row number in the data file."""
    labels = pd.read_csv(f"results/urgency_{name}_labels.csv")
    texts = pd.read_csv(f"data/{name}.csv")["text"].iloc[labels[row]]
    return texts, labels["urgent"]


def score(urgent, answers):
    return {
        "precision": round(precision_score(urgent, answers), 3),  # of those flagged, how many were urgent
        "recall": round(recall_score(urgent, answers), 3),        # of the urgent ones, how many were caught
        "f1": round(f1_score(urgent, answers), 3),
    }


def main():
    texts, urgent = read("train", "train_row")
    # Learn from 4 parts, check on the 5th part, and repeat 5 times
    inside = cross_val_score(make_model(), texts, urgent, cv=5, scoring="f1").mean()
    model = make_model().fit(texts, urgent)
    joblib.dump(model, PATH)

    # The final exam: 200 test complaints. Do not change the model to fit them
    test_texts, test_urgent = read("test", "test_row")
    chances = model.predict_proba(test_texts)[:, 1]
    reasons = [check(text) for text in test_texts]
    together = [int(is_urgent(chance, why)) for chance, why in zip(chances, reasons)]
    results = {
        "labelled_by": "Claude (AI), not a person",
        "train_complaints": len(texts),
        "test_complaints": len(test_texts),
        "test_urgent": int(test_urgent.sum()),
        "f1_inside_training_data": round(inside, 3),
        "test_model": score(test_urgent, model.predict(test_texts)),
        "test_keyword_rules": score(test_urgent, [int(bool(why)) for why in reasons]),
        "test_model_and_rules": score(test_urgent, together),  # what the website uses
    }
    with open("results/urgency_model.json", "w") as file:
        json.dump(results, file, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
