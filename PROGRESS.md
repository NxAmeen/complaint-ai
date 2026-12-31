# Progress

Read this first in a new session. Do not redo finished steps.

## Finished
1. Setup: `.venv` with Python 3.12.16 and all packages.
2. `python run_all.py --fast`: finished with no errors.
3. Categories: 11, and `src/teams.py` covers all of them.
4. Tests: 6 of 6 pass.
5. Website: tried with 5 complaints, all got the right type and team.
6. Malayalam explanation of every Python file: given in chat.
7. DistilBERT trained on 20,000 rows.
8. `notebooks/walkthrough.ipynb` run and saved with its output and charts.
9. `README.md` has all the real scores. Tests run again: 6 of 6 pass.
10. Pushed to a private GitHub repository: https://github.com/NxAmeen/complaint-ai

## Scores measured (from `results/`)
- Linear SVM: test macro F1 0.7128, accuracy 0.8126. Validation 0.7270.
- Logistic Regression: validation 0.7182.
- July (drift): macro F1 0.7145. No retraining needed.
- DistilBERT (20,000 rows): test macro F1 0.6881. The simple model wins.

## Code changes
- `src/train_distilbert.py`: full model name, because the old short name no longer downloads.
- `src/train_distilbert.py`: saves its progress every 250 steps and continues after a stop.

## Still to do (owner decides)
- [ ] Put a Gemini key in `.env` to try LLM replies.
- [ ] Label 300 complaints to measure the urgency rules: `python -m src.urgency_score`.
- [ ] Deployment: the owner chose Google Cloud Run (1 Jan 2027), public, without the Gemini key.
  - Done: `gcloud` installed, `.gcloudignore` made, upload list and Linux packages checked.
  - Google sign-in done. The project ID `complaint-ai` is not in the signed-in account, and that account has no billing account.
  - Waiting for the owner: the correct project ID (or the other Google account), and billing turned on.
  - Then: `gcloud run deploy complaint-ai --source . --project PROJECT_ID --region asia-south1 --port 8000 --memory 2Gi --max-instances 1 --allow-unauthenticated`
  - Measured on CPU: about 690 MB peak memory, 0.05 seconds per complaint, 75 MB upload.

## Known limits
- Urgency rules missed a possible identity theft ("a loan I never opened"). Not changed.
- Draft replies use the template until the owner puts a Gemini key in `.env`.
