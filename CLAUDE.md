# Notes for Claude in VS Code

The code is written and was tested on made-up sample data only. It has not been run on the real CFPB data.
The owner is learning: keep code simple, and explain each step and changed line in simple words.

## Finish the project
1. Make a Python 3.12 environment in `.venv` and install `requirements.txt`.
2. Run `python run_all.py --fast`. If `clean_data` reports missing columns, fix `COLUMNS` in `src/clean_data.py`.
3. Show the owner the category counts. Check that `src/teams.py` covers every product name.
4. Run `python -m pytest`, then start the website and try the example.
5. Run `python -m src.train_distilbert`. If it is slow, set `BERT_ROWS=5000`.
6. Run `notebooks/walkthrough.ipynb` so that it keeps its output and charts.
7. Put the real numbers from `results/` in README.md. Never write a number that was not measured. If the simple model beats DistilBERT, say so.

## Rules
- The owner puts the API key in `.env`. Never ask for it in chat, print it or commit it.
- Do not commit `data/` or `models/`.
- Do not tune anything on `test.csv` or `drift.csv`.
- Ask before pushing to GitHub or deploying.
