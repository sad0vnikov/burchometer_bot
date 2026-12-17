FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY src/burchometr/ ./burchometr/
USER 10001:10001
CMD ["python", "-m", "burchometr"]
