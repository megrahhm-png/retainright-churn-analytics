# One image recipe for both Streamlit apps: --build-arg APP_DIR=dashboards/streamlit or dashboards/monitoring
FROM python:3.11-slim
ARG APP_DIR
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY ${APP_DIR}/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY .streamlit/ .streamlit/
COPY src/ src/
COPY configs/ configs/
COPY models/retainright_churn_model.joblib models/
COPY dashboards/ dashboards/
RUN useradd --create-home viewer && mkdir -p logs && chown viewer logs
USER viewer
ENV APP_DIR=${APP_DIR}
EXPOSE 8501
HEALTHCHECK --interval=10s --start-period=20s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["sh", "-c", "exec streamlit run ${APP_DIR}/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]
