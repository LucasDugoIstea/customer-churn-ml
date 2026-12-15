# Imagen de la API de churn.
# El modelo entra ya exportado del Model Registry (scripts/export_model.py):
# la imagen no necesita el mlflow.db ni credenciales para arrancar.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MODEL_URI=/app/models/production

WORKDIR /app

# Primero las dependencias, asi Docker reusa esta capa si solo cambia el codigo
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY params.yaml .
COPY src/ src/
COPY app/ app/
COPY models/production/ models/production/

# Usuario sin privilegios: la API no necesita ser root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
