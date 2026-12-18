FROM python:3.11.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY kubeflow ./kubeflow
RUN pip install --no-cache-dir ".[training,orchestration,data]" \
    && dvc init --no-scm \
    && dvc remote add --default storage s3://mlops-data/dvc \
    && useradd --uid 10001 --create-home app \
    && chown -R app:app /app
ENV PYTHONDONTWRITEBYTECODE=1
USER app
EXPOSE 8080
CMD ["uvicorn", "ml_platform.gateway:app", "--host", "0.0.0.0", "--port", "8080"]
