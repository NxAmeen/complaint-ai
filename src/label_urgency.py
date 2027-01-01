"""Label complaints one at a time: python -m src.label_urgency
Every answer is saved at once, so you can stop and continue whenever you like."""
import os
import textwrap
import pandas as pd
from src.urgency_score import PATH


def save(data):
    # Write to a temporary name first, so a stop while saving cannot break the file
    data.to_csv(PATH + ".part", index=False)
    os.replace(PATH + ".part", PATH)


def main():
    if not os.path.exists(PATH):
        print("First run: python -m src.urgency_score")
        return
    data = pd.read_csv(PATH, dtype=str)
    todo = list(data.index[data["urgent"].isna()])  # rows without an answer
    print("Will this person be seriously harmed if the bank waits a few days?")
    place = 0
    while place < len(todo):
        row = todo[place]
        print("\n" + "=" * 80)
        print(f"Labelled: {data['urgent'].notna().sum()} of {len(data)}\n")
        print(textwrap.fill(data.loc[row, "text"], 80))
        answer = input("\n1 = urgent, 0 = not urgent, s = skip, b = back, q = stop: ").strip().lower()
        if answer in ["0", "1"]:
            data.loc[row, "urgent"] = answer
            save(data)
            place += 1
        elif answer == "s":
            place += 1
        elif answer == "b":
            place = max(place - 1, 0)
        elif answer == "q":
            break
        else:
            print("Please type 1, 0, s, b or q")
    print("\nSaved. Labelled:", data["urgent"].notna().sum(), "of", len(data))
    print("See your score: python -m src.urgency_score")


if __name__ == "__main__":
    main()
