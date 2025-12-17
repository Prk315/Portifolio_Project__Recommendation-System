FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY examples/ ./examples/
COPY setup.py .

# Install package
RUN pip install -e .

# Create directories for data and models
RUN mkdir -p data/raw models/saved_models results

# Expose API port
EXPOSE 8000

# Default command (can be overridden)
CMD ["python", "examples/run_api.py"]
