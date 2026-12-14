FROM python:3.12-slim AS dependencies
COPY backend/requirements.txt backend/requirements.lock /tmp/
# The lock file pins every package to the versions validated by the Docker recipe.
RUN pip install --no-cache-dir --prefix=/install -r /tmp/requirements.txt -c /tmp/requirements.lock

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=dependencies /install /usr/local
COPY src ./src
COPY backend ./backend
RUN useradd --uid 10001 --create-home colorizer && mkdir -p /app/reports/monitoring \
    && chown -R colorizer:colorizer /app/reports
USER colorizer
ENV MODEL_PATH=/app/models/export/reviewed_selected_20261127/colorizer.onnx
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request,json; r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health')); assert r['model_ready']"
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
