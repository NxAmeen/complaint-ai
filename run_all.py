"""Run the whole project in order: python run_all.py
To skip the slow DistilBERT step: python run_all.py --fast"""
import subprocess
import sys

steps = ["download_data", "clean_data", "train_model", "train_urgency", "train_distilbert", "search", "topics", "check_drift"]
if "--fast" in sys.argv:
    steps.remove("train_distilbert")

for step in steps:
    print("\n=====", step, "=====", flush=True)
    # check=True stops everything if a step fails
    subprocess.run([sys.executable, "-m", "src." + step], check=True)
print("\nDone. Start the website with: uvicorn api.main:app --reload")
