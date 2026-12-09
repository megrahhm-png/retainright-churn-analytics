FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi==0.115.4 uvicorn==0.32.0 pydantic==2.9.2 scikit-learn==1.5.2 xgboost==2.1.2 pandas==2.2.3
COPY src/ src/
COPY configs/ configs/
EXPOSE 8000
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
