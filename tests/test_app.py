import os
import pandas as pd
import pytest
from src.clean_data import clean_text
from src.reply import make_prompt, template
from src.teams import team_for
from src.urgency import check, is_urgent


def test_clean_text_removes_hidden_parts():
    text = pd.Series(["On XX/XX/2026 XXXX charged me {$1,000.00}\n twice"])
    assert clean_text(text)[0] == "on charged me money twice"


def test_urgent():
    assert check("Someone used my card without my permission") == ["Possible fraud or theft"]
    assert check("I cannot pay my rent this month") == ["Cannot pay for basics"]


def test_not_urgent():
    assert check("Please correct the spelling of my street name") == []


def test_model_and_rules_together():
    assert is_urgent(0.6, [])
    assert is_urgent(0.4, ["Possible fraud or theft"])
    assert not is_urgent(0.4, [])
    assert not is_urgent(0.2, ["Possible fraud or theft"])


def test_teams():
    assert team_for("Credit card") == "Cards team"
    assert team_for("Student loan") == "Loans team"
    assert team_for("Something new") == "General support team"


def test_reply_helpers():
    similar = [{"issue": "Fees", "outcome": "Closed with explanation", "text": "a fee"}]
    assert "Closed with explanation" in make_prompt("help", "Credit card", similar)
    assert "Credit card" in template("Credit card")


@pytest.mark.skipif(not os.path.exists("models/chroma"), reason="train the models first")
def test_api(monkeypatch):
    # Tests must not spend LLM credits
    monkeypatch.setenv("GEMINI_API_KEY", "")
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.post("/analyze", json={"text": "short"}).status_code == 422
        answer = client.post("/analyze", json={"text": "My credit card was stolen and used for visa charges"})
        assert answer.status_code == 200
        assert answer.json()["urgent"] is True
        assert len(answer.json()["similar"]) == 5


def test_label_tool(tmp_path, monkeypatch):
    from src import label_urgency

    # Use a small made-up file, never the real labels
    path = str(tmp_path / "labels.csv")
    pd.DataFrame({"text": ["one", "two", "three", "four"], "urgent": [None, None, None, "0"]}).to_csv(path, index=False)
    monkeypatch.setattr(label_urgency, "PATH", path)
    # Label one, a wrong key, skip two, go back to two, label it, stop
    answers = iter(["1", "x", "s", "b", "0", "q"])
    monkeypatch.setattr("builtins.input", lambda question: next(answers))
    label_urgency.main()
    saved = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert saved["urgent"].tolist() == ["1", "0", "", "0"]
    assert saved["text"].tolist() == ["one", "two", "three", "four"]


def test_urgency_model():
    from src.train_urgency import make_model

    texts = ["money was stolen from my account", "someone stole money from my account",
             "please correct my credit report", "please fix my credit report"]
    model = make_model().fit(texts, [1, 1, 0, 0])
    assert model.predict(["they stole my money", "fix my report please"]).tolist() == [1, 0]
