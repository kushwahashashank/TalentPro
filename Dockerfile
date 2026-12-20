FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    PORT=7860

WORKDIR /app

# Create non-root user (UID 1000 matches Hugging Face Spaces runtime)
RUN useradd -m -u 1000 appuser && mkdir -p /home/appuser/.cache/huggingface && chown -R appuser:appuser /app /home/appuser

# Install CPU-only PyTorch first to keep the image small, then project dependencies
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e . \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn talent_pro.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
