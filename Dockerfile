# Production image for the CV compatibility app.
# Build:  docker build -t cv-compat .
# Run:    docker run -p 8080:8080 --env-file .env cv-compat
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# System libs needed by pdfplumber/pillow at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg62-turbo zlib1g curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY data/skills/ ./data/skills/
COPY scripts/fetch_minilm.py ./scripts/
COPY .streamlit/config.toml ./.streamlit/config.toml

# Download and verify the sentence encoder at build time so the first request is fast
RUN python scripts/fetch_minilm.py

RUN useradd -m appuser && mkdir -p data/usage data/cache && chown -R appuser /app
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD curl -fsS http://localhost:8080/_stcore/health || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.port=8080", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
