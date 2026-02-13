FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (curl for healthchecks if needed)
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ .

# Run the seed script to load data, then start the server
CMD python seed.py && uvicorn main:app --host 0.0.0.0 --port 8000
