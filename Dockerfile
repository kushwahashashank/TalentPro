FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_PROVIDER=gemini \
    DENSE_EMBEDDING_MODEL=gemini-embedding-001 \
    DENSE_EMBEDDING_DIM=1024 \
    PORT=8000

WORKDIR /app

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e . \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn talent_pro.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
