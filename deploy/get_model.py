"""Runs on the server while it builds: downloads the MiniLM model, which is too big to upload on the free plan."""
import hashlib
import urllib.request

# One exact version, so the model can never change without us knowing
URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
SHA256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"

urllib.request.urlretrieve(URL + "tokenizer.json", "models/tokenizer.json")
urllib.request.urlretrieve(URL + "onnx/model.onnx", "models/model.onnx")
with open("models/model.onnx", "rb") as file:
    # Stop if the file is broken or is not the one we tested
    if hashlib.sha256(file.read()).hexdigest() != SHA256:
        raise SystemExit("The downloaded model is not the tested one")
print("Model downloaded")
