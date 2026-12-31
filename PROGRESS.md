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
- [ ] Deployment: the owner asked for it on 1 Jan 2027. Waiting for the owner to choose a host.
  - Measured on CPU: about 690 MB peak memory, 0.05 seconds per complaint, 75 MB upload.
  - Render free (512 MB) is too small. Hugging Face Docker Spaces need PRO ($9 a month).
  - Google Cloud Run fits its free monthly limits but needs a payment card. It also needs a `.gcloudignore`,
    because `.gitignore` leaves out `models/`, which the website needs.

## Known limits
- Urgency rules missed a possible identity theft ("a loan I never opened"). Not changed.
- Draft replies use the template until the owner puts a Gemini key in `.env`.
