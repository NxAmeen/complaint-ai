"""Step 4: train DistilBERT and compare it with the simple model on the same test set."""
import json
import os
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NAME = os.getenv("BERT_MODEL", "distilbert/distilbert-base-uncased")
ROWS = int(os.getenv("BERT_ROWS", "20000"))  # fewer rows = faster training
EPOCHS = 2
# Progress is saved here, so a stopped run can continue where it was
CHECKPOINT = f"models/distilbert_checkpoint_{ROWS}.pt"

# Use the Mac's GPU (mps) or an NVIDIA GPU (cuda) when there is one
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def main():
    torch.manual_seed(42)
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    train = train.sample(min(len(train), ROWS), random_state=42)

    # The model needs numbers, not names: Mortgage -> 3
    labels = sorted(train["product"].unique())
    number_of = {label: i for i, label in enumerate(labels)}
    test = test[test["product"].isin(labels)]

    tokenizer = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        NAME, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id=number_of,
    ).to(device)

    def make_batch(rows):
        """Turn a few (text, product) pairs into tensors. Only the first 256 word pieces are read."""
        texts = [row[0] for row in rows]
        answers = [number_of[row[1]] for row in rows]
        batch = tokenizer(texts, truncation=True, max_length=256, padding=True, return_tensors="pt")
        batch["labels"] = torch.tensor(answers)
        return batch.to(device)

    train_rows = list(zip(train["text"], train["product"]))
    test_rows = list(zip(test["text"], test["product"]))
    train_loader = DataLoader(train_rows, batch_size=16, shuffle=True, collate_fn=make_batch)
    test_loader = DataLoader(test_rows, batch_size=32, collate_fn=make_batch)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    done = 0  # how many steps are already finished
    if os.path.exists(CHECKPOINT):
        saved = torch.load(CHECKPOINT, map_location="cpu")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        done = saved["done"]
        del saved  # free the memory
        print("Continuing after step", done)

    model.train()
    for epoch in range(EPOCHS):
        torch.manual_seed(42 + epoch)  # the same order every time, so we can skip finished steps
        for step, batch in enumerate(train_loader):
            if epoch * len(train_loader) + step < done:
                continue
            loss = model(**batch).loss   # how wrong was the model?
            loss.backward()              # which weights caused it?
            optimizer.step()             # correct them a little
            optimizer.zero_grad()        # forget the old corrections
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(train_loader)} loss {loss.item():.3f}")
            if (step + 1) % 250 == 0 or step + 1 == len(train_loader):
                done = epoch * len(train_loader) + step + 1
                state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "done": done}
                # Write to a temporary name first, so a stop while saving cannot break the old file
                torch.save(state, CHECKPOINT + ".part")
                os.replace(CHECKPOINT + ".part", CHECKPOINT)
                print("Progress saved at step", done)

    model.eval()
    pred = []
    with torch.no_grad():  # testing only, no learning
        for batch in test_loader:
            pred += model(**batch).logits.argmax(dim=1).tolist()
    answers = [number_of[p] for p in test["product"]]
    score = round(f1_score(answers, pred, average="macro"), 4)

    model.save_pretrained("models/distilbert")
    tokenizer.save_pretrained("models/distilbert")
    with open("results/distilbert.json", "w") as file:
        json.dump({"test_macro_f1": score, "train_rows": len(train), "device": device}, file, indent=2)
    os.remove(CHECKPOINT)  # finished, so it is not needed any more
    print("DistilBERT test macro F1:", score)


if __name__ == "__main__":
    main()
