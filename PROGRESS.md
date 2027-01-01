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
10. Pushed to GitHub (public since 1 Jan 2027): https://github.com/NxAmeen/complaint-ai
11. Website live on Vercel's free Hobby plan: https://complaint-ai-beige.vercel.app (public, no Gemini key).
    Tested live with 25 complaints: same answers as on the Mac on all 25, about 0.6 seconds each.
    GitHub is disconnected from Vercel, so a push does not change the website.
    To update it: `.venv/bin/python -m deploy.make_site`, then `npx vercel@latest deploy --prod` inside `deploy/site`.

## Scores measured (from `results/`)
- Linear SVM: test macro F1 0.7128, accuracy 0.8126. Validation 0.7270.
- Logistic Regression: validation 0.7182.
- July (drift): macro F1 0.7145. No retraining needed.
- DistilBERT (20,000 rows): test macro F1 0.6881. The simple model wins.
- Urgency keyword rules, against labels by Claude (AI) on all 300 rows: precision 0.670, recall 0.648, F1 0.659.
  First 100 rows only: F1 0.618. Labels are in `data/urgency_labels_claude.csv`. Not a human measurement.
- New urgency rules were tried and NOT used. Rows 100-299: old F1 0.677, new F1 0.600 (new minus old: -0.184 to 0.026).
  The new rules are kept in `results/urgency_rules_tried.py`, scores in `results/urgency_claude_200.json`.
  They were overfitted to 100 training complaints. Do not change rules to fit these 300 rows; they are test data and have now been read.

## Code changes
- `src/train_distilbert.py`: full model name, because the old short name no longer downloads.
- `src/train_distilbert.py`: saves its progress every 250 steps and continues after a stop.

## Still to do (owner decides)
- [ ] Put a Gemini key in `.env` to try LLM replies.
- [ ] Optional: the owner is labelling `data/urgency_labels.csv` (300 rows, made 1 Jan 2027): 1 = urgent, 0 = not urgent.
  Labelling tool: `.venv/bin/python -m src.label_urgency`. It saves every answer and continues where it stopped.
  Never make this file again, or the labels are lost. When done: `.venv/bin/python -m src.urgency_score`, then add the scores to `README.md`.
  Use these rows only to measure the rules. They come from the test data.

## Known limits
- Urgency rules missed a possible identity theft ("a loan I never opened"). Not changed.
- Draft replies use the template until the owner puts a Gemini key in `.env`.

## Small urgency model (connected in the code, NOT on the live website yet)
- Train it again: `.venv/bin/python -m src.train_urgency`. It saves `models/urgency.joblib` and `results/urgency_model.json`.
- Labels by Claude (AI): 500 training complaints (172 urgent) and 200 test complaints (60 urgent), in `results/urgency_*_labels.csv`.
- Seven simple set-ups were compared on training data only. TF-IDF + Logistic Regression won and was locked before the test labels were made.
- Test: model F1 0.780, keyword rules F1 0.661. Model minus rules: 0.02 to 0.22 (95% range).
- Do not tune on these 200; a new fair test needs new unread complaints.
- The website code now uses model and rules together: urgent if chance >= 0.5, or >= 0.35 and a rule matches (`is_urgent` in `src/urgency.py`).
  Why: the model alone misses short messages like "My credit card was stolen". Chosen on training data: F1 0.787, model alone 0.783.
  Test, measured once after choosing: precision 0.730, recall 0.767, F1 0.748. Same 46 caught as the model alone, 17 false alarms instead of 12.
- Still missed: "They will repossess my car tomorrow and I need it for work".
- Checked on the Mac: 9 tests pass; full and light versions gave the same answers on 33 of 33 complaints. `deploy/site` is made and ready.
- Left (ask the owner first): push, then `npx vercel@latest deploy --prod` inside `deploy/site`.
