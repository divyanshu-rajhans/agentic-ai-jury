FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_OLLAMA=0

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY order_fulfillment_graph.py .

RUN mkdir -p /app/data \
    && useradd --create-home --uid 10001 app \
    && chown app:app /app/data

USER app
WORKDIR /app/data

CMD sh -c "python /app/order_fulfillment_graph.py; cp /app/data/report.html /app/data/index.html; exec python -m http.server ${PORT:-10000} --bind 0.0.0.0 --directory /app/data"