# Monitoring and retraining jobs. Data is mounted at run time and never baked in.
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-monitoring.txt .
RUN pip install --no-cache-dir -r requirements-monitoring.txt
COPY src/ src/
COPY configs/ configs/
COPY models/retainright_churn_model.joblib models/
CMD ["python", "-m", "src.monitoring.run_monitoring"]
