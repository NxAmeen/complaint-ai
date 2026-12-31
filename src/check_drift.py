"""Step 7: does the model still work on complaints from July, months after its training data?"""
import json
import joblib
import pandas as pd
from sklearn.metrics import f1_score


def main():
    tfidf = joblib.load("models/tfidf.joblib")
    model = joblib.load("models/model.joblib")
    scores = {}
    for name in ["test", "drift"]:
        data = pd.read_csv(f"data/{name}.csv")
        pred = model.predict(tfidf.transform(data["text"]))
        scores[name] = round(f1_score(data["product"], pred, average="macro"), 4)

    train = pd.read_csv("data/train.csv")["product"].value_counts(normalize=True)
    july = pd.read_csv("data/drift.csv")["product"].value_counts(normalize=True)
    # How much did the share of each complaint type change?
    change = (july.reindex(train.index).fillna(0) - train).round(3)
    drop = round(scores["test"] - scores["drift"], 4)
    result = {
        "march_macro_f1": scores["test"],
        "july_macro_f1": scores["drift"],
        "drop": drop,
        "retrain": drop > 0.05,
        "change_in_share": change.to_dict(),
    }
    with open("results/drift.json", "w") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
