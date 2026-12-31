"""Optional: measure the urgency rules against your own labels.
First run: makes data/urgency_labels.csv. Fill the `urgent` column with 1 or 0.
Second run: compares the rules with your answers."""
import os
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from src.urgency import check

PATH = "data/urgency_labels.csv"


def main():
    if not os.path.exists(PATH):
        sample = pd.read_csv("data/test.csv").sample(300, random_state=1)[["text"]]
        sample["urgent"] = ""
        sample.to_csv(PATH, index=False)
        print("Made", PATH, "- fill the urgent column with 1 or 0, then run this again")
        return
    data = pd.read_csv(PATH).dropna(subset=["urgent"])
    if data.empty:
        print("No labels yet. Fill the urgent column in", PATH)
        return
    mine = data["urgent"].astype(int)
    rules = [int(bool(check(text))) for text in data["text"]]
    print("Labelled:", len(data))
    print("Precision:", round(precision_score(mine, rules, zero_division=0), 3))
    print("Recall:", round(recall_score(mine, rules, zero_division=0), 3))
    print("F1:", round(f1_score(mine, rules, zero_division=0), 3))


if __name__ == "__main__":
    main()
