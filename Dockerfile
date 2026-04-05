# Location: aldr/Dockerfile

FROM python:3.11-slim

LABEL maintainer="ALDR Team"
LABEL description="OpenEnv environment for AI legal document review"
LABEL version="1.0.0"

RUN groupadd -r aldr && useradd -r -g aldr aldr

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY openenv.yaml .
COPY server.py .
COPY inference.py .
COPY src/ ./src/
COPY contracts/ ./contracts/
COPY policies/ ./policies/

RUN touch src/__init__.py

RUN chown -R aldr:aldr /app

USER aldr

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]