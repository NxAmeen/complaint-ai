# Bank complaint AI

Reads a customer complaint, finds its type, sends it to the right team, flags urgent cases,
finds similar past complaints and drafts a reply for a person to check.

**Live demo:** https://complaint-ai-beige.vercel.app

## Results

Measured on the real CFPB data. Training: January-February 2026. Test: 18,782 complaints from March 2026, in 11 categories.

| Model | Rows trained on | Test macro F1 (March 2026) |
|---|---|---|
| TF-IDF + Linear SVM (used by the website) | 24,793 | **0.7128** |
| DistilBERT | 20,000 | 0.6881 |

**The simple model beat DistilBERT** by 0.0247. The comparison is not perfectly equal: DistilBERT trained on
fewer rows, read only the first 256 word pieces of each complaint, gave small categories no extra weight, and was not tuned.

- Test accuracy of the Linear SVM: 0.8126.
- Validation macro F1, used to choose the simple model: Linear SVM 0.7270, Logistic Regression 0.7182.
- Drift: macro F1 on July 2026 complaints is 0.7145, so there is no drop and no need to retrain.
- Best categories (test F1): Mortgage 0.93, Student loan 0.90, Debt collection 0.89.
- Weakest categories (test F1): Debt or credit management 0.40, Prepaid card 0.44. They have the fewest training examples.

![Confusion matrix on the test set](results/confusion_matrix.png)

## Data

CFPB Consumer Complaint Database [narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
The CFPB stopped publishing complaint texts in August 2026, so the project uses the archive:
January-February 2026 to train, March to test, July to check drift.

## Run it

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # or: python run_all.py --fast (skips DistilBERT)
cp .env.example .env         # optional: add a Gemini key for LLM replies
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000. Tests: `python -m pytest`. Experiments: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

With Docker, after training: `docker build -t complaint-ai .` then
`docker run -p 8000:8000 --env-file .env complaint-ai`

## How it works

| File | Job |
|---|---|
| `src/download_data.py` | Downloads the three archive files |
| `src/clean_data.py` | Removes hidden text, duplicates and tiny categories |
| `src/train_model.py` | Compares two models and saves the better one |
| `src/train_distilbert.py` | Trains DistilBERT for comparison |
| `src/search.py` | Finds similar complaints (MiniLM + ChromaDB) |
| `src/topics.py` | Finds new topics (BERTopic) |
| `src/check_drift.py` | Checks the model on later complaints |
| `src/urgency.py`, `src/teams.py` | Urgency rules and team routing |
| `src/train_urgency.py` | Trains a small urgency model and compares it with the rules |
| `src/reply.py` | Drafts the reply |
| `api/main.py`, `frontend/index.html` | The website |
| `deploy/` | Makes a light version of the website, without PyTorch, for free hosting |

## Limits

- The website uses the TF-IDF model because it is small and fast. DistilBERT is a comparison.
- The website flags urgent cases with keyword rules. A small trained model (`src/train_urgency.py`) is better, but the website does not use it yet.
  On 200 test complaints: model precision 0.793, recall 0.767, F1 0.780; keyword rules precision 0.627, recall 0.700, F1 0.661
  (95% range for the model's F1 about 0.69 to 0.86). It learned from 500 training complaints. Scores are in `results/urgency_model.json`.
- **All these urgency labels were made by an AI (Claude), not a person.** Claude read long complaints in shortened form and already knew the keyword rules.
  The model still misses about 1 in 4 urgent complaints, including some about foreclosure and repossession.
- A longer set of keyword rules was tried and not used, because it scored lower on complaints not read before. See `results/urgency_claude_200.json`.
- The rules are not yet measured against a person's labels. To do that: run `python -m src.urgency_score` to make
  300 rows, label them with `python -m src.label_urgency`, then run `python -m src.urgency_score` again.
- The archive has complaints and outcomes, but no real bank replies, so draft quality needs human review.
- Credit reporting is 89% of all January-February complaints, but few of those include a text, so it is only 2.5% of the training data.
- People chose to publish these US complaints. They do not represent all bank customers.

## License

[MIT](LICENSE). The complaint data comes from the CFPB and is not covered by this license.
