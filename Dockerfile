FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml ./
COPY src/burchometr/ ./src/burchometr/
RUN python -m pip install --no-cache-dir .
USER 10001:10001
CMD ["python", "-m", "burchometr"]
