"""Everything the website needs, in one place."""
import joblib
import pandas as pd
from src.clean_data import clean_text
from src.reply import draft
from src.search import Search
from src.teams import team_for
from src.urgency import check, is_urgent


class ComplaintAI:
    def __init__(self):
        self.tfidf = joblib.load("models/tfidf.joblib")
        self.model = joblib.load("models/model.joblib")
        self.urgency = joblib.load("models/urgency.joblib")
        self.search = Search()

    def analyze(self, complaint):
        # Clean new text exactly like the training text
        text = clean_text(pd.Series([complaint]))[0]
        chances = self.model.predict_proba(self.tfidf.transform([text]))[0]
        best = chances.argmax()
        product = str(self.model.classes_[best])
        confidence = round(float(chances[best]), 2)
        reasons = check(complaint)
        # The second number is the chance that the complaint is urgent
        urgent_chance = self.urgency.predict_proba([text])[0][1]
        similar = self.search.find(text)
        reply, writer = draft(complaint, product, similar)
        return {
            "product": product,
            "confidence": confidence,
            # Below 50% a person should choose the type
            "needs_review": confidence < 0.5,
            "team": team_for(product),
            "urgent": is_urgent(urgent_chance, reasons),
            "reasons": reasons,
            "similar": similar,
            "reply": reply,
            "reply_by": writer,
        }
