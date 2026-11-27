# ==============================================================================
# ODYSSEUS FRAUD FEATURE STORE - ROOTLESS CONTAINERFILE (DOCKER / PODMAN)
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Create non-privileged rootless user (UID 10001) per Odysseus MLOps Rule #2
RUN groupadd -g 10001 odysseus && \
    useradd -u 10001 -g odysseus -m -s /bin/bash odysseus

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=odysseus:odysseus . /app

USER 10001:10001

EXPOSE 8005

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8005"]
