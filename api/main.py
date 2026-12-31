"""The web server. Start it with: uvicorn api.main:app --reload"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from src.predict import ComplaintAI


@asynccontextmanager
async def lifespan(app):
    # Load the models once, when the server starts
    app.state.ai = ComplaintAI()
    yield


app = FastAPI(title="Bank complaint AI", lifespan=lifespan)


class Complaint(BaseModel):
    text: str = Field(min_length=15, max_length=5000)


@app.get("/")
def home():
    return FileResponse("frontend/index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(complaint: Complaint):
    return app.state.ai.analyze(complaint.text)
