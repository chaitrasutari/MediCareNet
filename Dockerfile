FROM python:3.11-slim

WORKDIR /app

# XGBoost needs libgomp at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app.py .

ENV MODEL_PATH=src/models/XGBoost_model.pkl PORT=5000
EXPOSE 5000
# gunicorn rather than the Flask development server.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "src.api.app:app"]
