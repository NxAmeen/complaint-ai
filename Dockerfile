FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
# The CPU version of PyTorch is much smaller
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements-api.txt
# Save the embedding model inside the image, so the server starts without downloading it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
COPY src src
COPY api api
COPY frontend frontend
COPY models models
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
