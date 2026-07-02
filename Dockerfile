FROM python:3.9-slim

WORKDIR /app

# Install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and required inputs
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Run the pipeline with in-container paths (no hardcoded absolute paths,
# everything is passed via CLI args as required by the assessment)
CMD ["python", "run.py", \
     "--input", "data.csv", \
     "--config", "config.yaml", \
     "--output", "metrics.json", \
     "--log-file", "run.log"]
