"""Step 3: train two models, compare them and save the better one."""
import json
import joblib
import matplotlib
import mlflow
import pandas as pd

matplotlib.use("Agg")  # save charts to files, open no window
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    # 80% to learn from, 20% to choose the better model
    X_train, X_val, y_train, y_val = train_test_split(
        train["text"], train["product"], test_size=0.2, random_state=42, stratify=train["product"]
    )

    # Turn words into numbers. fit only on training text
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_features=30000)
    X_train_num = tfidf.fit_transform(X_train)
    X_val_num = tfidf.transform(X_val)

    # "balanced" gives small categories the same importance as big ones.
    # LinearSVC has no confidence score, so CalibratedClassifierCV adds one
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3),
    }

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("complaint-type")
    scores = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train_num, y_train)
            score = f1_score(y_val, model.predict(X_val_num), average="macro")
            scores[name] = round(score, 4)
            mlflow.log_param("model", name)
            mlflow.log_metric("validation_macro_f1", score)
        print(name, "validation macro F1:", scores[name])

    # The final exam: March complaints, used once, with the winner only
    best_name = max(scores, key=scores.get)
    best = models[best_name]
    pred = best.predict(tfidf.transform(test["text"]))
    print("Best:", best_name)
    print(classification_report(test["product"], pred, zero_division=0))

    results = {
        "validation_macro_f1": scores,
        "best_model": best_name,
        "test_macro_f1": round(f1_score(test["product"], pred, average="macro"), 4),
        "test_accuracy": round(accuracy_score(test["product"], pred), 4),
        "train_rows": len(X_train),
        "test_rows": len(test),
    }
    with open("results/model.json", "w") as file:
        json.dump(results, file, indent=2)

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(
        test["product"], pred, normalize="true", values_format=".2f",
        xticks_rotation="vertical", cmap="Blues", ax=ax,
    )
    ax.set_title("Share of each true type predicted as each type (test set)")
    fig.savefig("results/confusion_matrix.png", bbox_inches="tight", dpi=130)

    joblib.dump(tfidf, "models/tfidf.joblib")
    joblib.dump(best, "models/model.joblib")
    print("Test macro F1:", results["test_macro_f1"])


if __name__ == "__main__":
    main()
