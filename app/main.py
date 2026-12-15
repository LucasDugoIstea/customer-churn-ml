"""API de prediccion de churn.

Levantar en desarrollo:

    uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

Con Docker Compose se levanta junto con Prometheus y Grafana (ver README).

Endpoints:
    GET  /health   el servicio esta vivo y que version del modelo cargo
    POST /predict  probabilidad de abandono y nivel de riesgo de un cliente
    GET  /metrics  metricas para Prometheus
    GET  /docs     documentacion Swagger generada por FastAPI
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from prometheus_client import Counter, Histogram, make_asgi_app

from app.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from src.inference.model_loader import load_model
from src.inference.predict import predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("churn_api")

# --- Metricas para Prometheus ----------------------------------------------
# Labels de baja cardinalidad: endpoint, status, version del modelo y riesgo.
# El request_id NO va como label (seria una serie nueva por pedido), va al log.
HTTP_REQUESTS = Counter(
    "http_requests_total", "Requests HTTP", ["method", "endpoint", "status"])
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds", "Duracion de los requests HTTP", ["endpoint"])
PREDICTIONS = Counter(
    "ml_predictions_total", "Predicciones hechas", ["model_version", "risk_level"])
PREDICTION_LATENCY = Histogram(
    "ml_prediction_latency_seconds", "Tiempo de la inferencia del modelo")
PREDICTION_SCORE = Histogram(
    "ml_prediction_score", "Distribucion de la probabilidad de churn",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# El modelo se carga una sola vez, al arrancar, y vive en memoria mientras la
# app atiende pedidos. Cargarlo en cada request seria leer de disco cada vez.
ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Si el modelo no carga, la app no arranca: se detecta al inicio y no con
    # el primer cliente.
    ml["model"] = load_model()
    logger.info("API lista con %s version %s (%s)",
                ml["model"].name, ml["model"].version, ml["model"].uri)
    yield
    ml.clear()


app = FastAPI(
    title="Churn Prediction API",
    description="Estima la probabilidad de que un cliente de telecomunicaciones abandone el servicio.",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def request_log(request: Request, call_next):
    """Le da un request_id a cada pedido y registra status y duracion.

    El request_id vuelve en el header X-Request-ID, asi un error que ve el
    cliente se puede buscar en los logs.
    """
    if request.url.path.startswith("/metrics"):
        return await call_next(request)

    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    inicio = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        duracion = time.perf_counter() - inicio
        HTTP_REQUESTS.labels(request.method, request.url.path, str(status)).inc()
        HTTP_LATENCY.labels(request.url.path).observe(duracion)
        logger.info("request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
                    request_id, request.method, request.url.path, status, duracion * 1000)


def to_dataframe(customer: CustomerFeatures) -> pd.DataFrame:
    """Del objeto validado por Pydantic a la tabla que espera el pipeline."""
    return pd.DataFrame([customer.model_dump()])


@app.get("/health", response_model=HealthResponse)
def health():
    modelo = ml["model"]
    return HealthResponse(
        status="ok",
        model_name=modelo.name,
        model_version=modelo.version,
        model_uri=modelo.uri,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(customer: CustomerFeatures, request: Request):
    request_id = request.state.request_id
    modelo = ml["model"]
    inicio = time.perf_counter()

    try:
        resultado = predict(modelo.pipeline, to_dataframe(customer))[0]
    except Exception:
        # Un error aca es del servidor (el contrato ya lo valido Pydantic).
        # Se loguea con el request_id para poder rastrearlo.
        logger.exception("request_id=%s error en la inferencia", request_id)
        raise HTTPException(
            status_code=500,
            detail={"error": "inference_failed", "request_id": request_id},
        )

    latencia = time.perf_counter() - inicio
    PREDICTION_LATENCY.observe(latencia)
    PREDICTIONS.labels(modelo.version, resultado["risk_level"]).inc()
    PREDICTION_SCORE.observe(resultado["probability"])

    logger.info(
        "request_id=%s model_version=%s probability=%.4f risk=%s latency_ms=%.1f",
        request_id, modelo.version, resultado["probability"],
        resultado["risk_level"], latencia * 1000,
    )
    return PredictionResponse(**resultado, model_version=modelo.version, request_id=request_id)
