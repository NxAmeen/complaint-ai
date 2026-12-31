"""Step 1: download three files from the CFPB narratives archive."""
import os
import requests

URL = "https://files.consumerfinance.gov/f/documents/"
FILES = {
    "train": "CCDB_Export_15_January_2026_through_February_2026.zip",
    "test": "CCDB_Export_16_March_2026.zip",
    "drift": "CCDB_Export_20_July_2026.zip",
}


def download(name):
    path = "data/" + name
    # Skip files we already have
    if os.path.exists(path):
        print("Already here:", name)
        return
    print("Downloading:", name)
    response = requests.get(URL + name, stream=True, timeout=60)
    # Stop with a clear error if the website refuses
    response.raise_for_status()
    # Write to a temporary name first, so a broken download is never mistaken for a full one
    with open(path + ".part", "wb") as file:
        # Save in 1 MB pieces, so the whole file never sits in memory
        for piece in response.iter_content(1024 * 1024):
            file.write(piece)
    os.rename(path + ".part", path)
    print("Saved:", name, round(os.path.getsize(path) / 1e6), "MB")


if __name__ == "__main__":
    for file_name in FILES.values():
        download(file_name)
