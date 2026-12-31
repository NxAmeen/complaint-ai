"""Step 2: clean the raw files and save three small CSV files."""
import pandas as pd
from src.download_data import FILES

# Long name in the CFPB file -> short name we use
COLUMNS = {
    "Product": "product",
    "Issue": "issue",
    "Company response to consumer": "outcome",
    "Consumer complaint narrative": "text",
}


def clean_text(text):
    """text is a pandas column of complaints."""
    # Hidden dates look like XX/XX/2026
    text = text.str.replace(r"XX/XX/\S*", " ", regex=True)
    # Hidden names and numbers look like XXXX
    text = text.str.replace("XX+", " ", regex=True)
    # Amounts look like {$100.00}
    text = text.str.replace(r"\{\$[\d,.]+\}", " money ", regex=True)
    # Turn many spaces and new lines into one space
    text = text.str.replace(r"\s+", " ", regex=True)
    return text.str.strip().str.lower()


def load(zip_name):
    path = "data/" + zip_name
    # Read one row first, to check that the columns are what we expect
    found = list(pd.read_csv(path, nrows=1).columns)
    missing = [name for name in COLUMNS if name not in found]
    if missing:
        raise SystemExit(f"Missing columns {missing} in {zip_name}. The file has: {found}")
    data = pd.read_csv(path, usecols=list(COLUMNS), dtype=str)
    data = data.rename(columns=COLUMNS)
    # Keep only complaints that have a written story and a product
    data = data.dropna(subset=["text", "product"])
    data["issue"] = data["issue"].fillna("Not given")
    data["outcome"] = data["outcome"].fillna("Not given")
    data["text"] = clean_text(data["text"])
    # Very short complaints teach the model nothing
    data = data[data["text"].str.split().str.len() >= 5]
    # Many people send the same template letter: keep one copy
    return data.drop_duplicates(subset="text")


def take(data, number):
    """Take at most `number` random rows. random_state gives the same rows every time."""
    return data.sample(min(len(data), number), random_state=42)


def main():
    train = load(FILES["train"])
    test = load(FILES["test"])
    drift = load(FILES["drift"])
    # A complaint the model has studied must not appear in its exam
    test = test[~test["text"].isin(train["text"])]
    drift = drift[~drift["text"].isin(train["text"])]
    # Keep only products with enough examples to learn from
    counts = train["product"].value_counts()
    big = counts[counts >= 200].index
    train = take(train[train["product"].isin(big)], 50000)
    test = take(test[test["product"].isin(big)], 20000)
    drift = take(drift[drift["product"].isin(big)], 20000)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    drift.to_csv("data/drift.csv", index=False)
    print("train:", len(train), "test:", len(test), "drift:", len(drift))
    print(train["product"].value_counts())


if __name__ == "__main__":
    main()
