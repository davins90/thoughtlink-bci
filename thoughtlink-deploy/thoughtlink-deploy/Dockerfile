FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

WORKDIR /src

# Copy app and model artifacts
COPY app/ /src/app/
COPY thoughtlink_system/ /src/thoughtlink_system/

EXPOSE 8501

# Cloud Run sets PORT env var, but Streamlit needs explicit port
# --server.enableCORS=false and --server.enableXsrfProtection=false needed for Cloud Run
CMD streamlit run app/app.py \
    --server.address 0.0.0.0 \
    --server.port ${PORT:-8501} \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --server.headless true
