FROM python:3.12-slim AS dependencies
RUN pip install --no-cache-dir --prefix=/install mlflow==3.10.0
FROM python:3.12-slim
COPY --from=dependencies /install /usr/local
WORKDIR /tracking
EXPOSE 5000
