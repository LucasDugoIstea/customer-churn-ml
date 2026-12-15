# customer-churn-ml

Trabajo integrador de Laboratorio de Minería de Datos (ISTEA, 2do cuatrimestre 2026).

Predicción de churn para una empresa de telecomunicaciones: con los datos de un
cliente el modelo da la probabilidad de que se vaya y un nivel de riesgo
(LOW, MEDIUM o HIGH). El dataset tiene 7043 clientes.

El objetivo es detectar a tiempo a los clientes con más chance de irse, para que
el área comercial intente retenerlos antes. Target: la columna Churn (Yes/No).

En la entrega 2 se agregó MLflow (runs y Model Registry), una API con FastAPI y
más tests. En el final se agregó Docker, Compose, CI/CD con GitHub Actions y GHCR,
y el monitoreo con Prometheus, Grafana y Evidently.

```
datos (DVC) -> train.py -> MLflow (runs + Model Registry) -> export_model.py
  -> imagen Docker -> GitHub Actions -> GHCR -> docker compose en Linux
  -> API /predict -> logs + Prometheus + Grafana, y drift con Evidently
```

## Estructura

```
app/            API (FastAPI + Pydantic)
src/            data, features, training, evaluation, inference
scripts/        promote_model.py, export_model.py y send_batch.py
tests/          pytest (datos inventados, no necesitan el dataset)
models/production/   el modelo exportado del registry, entra en la imagen
monitoring/     prometheus.yml, alertas, Grafana y el reporte de drift
.github/workflows/ci.yml   CI/CD
Dockerfile, compose.yaml
```

## Cómo correrlo

Con Python 3.13:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
dvc pull

pytest
python -m src.training.train
python -m scripts.promote_model
uvicorn app.main:app --port 8000
```

Los tests usan datos inventados y un MLflow temporal, así que andan sin el
dataset. El entrenamiento corre los 7 modelos de params.yaml y registra el mejor
como CustomerChurnModel con alias candidate; promote_model lo pasa a production.
La API carga el modelo que tenga el alias production. También se puede entrenar
con `dvc repro`.

Los runs se ven con `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Cada run
guarda parámetros, métricas, matriz de confusión y como tags el commit y el md5
del dataset.

## API

GET /health, POST /predict y la doc en /docs. Ejemplo:

```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.5,"TotalCharges":190.4}'
```

Devuelve prediction, probability, risk_level, la versión del modelo y un
request_id. Si falta un campo o viene algo raro (tenure negativo, un Contract que
no existe, etc.) devuelve 422. TotalCharges puede venir vacío porque pasa con los
clientes nuevos.

## Resultados

Split 80/20 estratificado, umbral 0.30.

| run | recall | f1 | roc_auc |
|---|---|---|---|
| baseline_dummy | 0.000 | 0.000 | 0.500 |
| logistic_C0.1 | 0.696 | 0.592 | 0.812 |
| logistic_C1 | 0.696 | 0.594 | 0.812 |
| logistic_C10 | 0.696 | 0.594 | 0.812 |
| forest_depth6 | 0.685 | 0.574 | 0.801 |
| forest_depth8 | 0.683 | 0.575 | 0.802 |
| forest_depth12 | 0.669 | 0.570 | 0.796 |

Elijo por roc_auc. Las logísticas empatan, me quedo con C=0.1 que es la más
regularizada. Los random forest dan peor cuanto más profundos.

Bajé el umbral a 0.30 porque lo que más cuesta es no detectar a un cliente que
se va. Con 0.50 el recall era 0.44 (208 falsos negativos) y con 0.30 pasa a 0.70
(113). Probé 0.25 pero sumaba muchos falsos positivos para lo poco que ganaba.

Riesgo: LOW menos de 0.30, MEDIUM hasta 0.60, HIGH arriba de eso. En el test se
fueron el 12.5% de los LOW, el 43.8% de los MEDIUM y el 68.6% de los HIGH.

## Docker

La imagen tiene la API y el modelo que estaba en production en el registry.
Como el contenedor no ve el mlflow.db, antes de armar la imagen se exporta:

```
python -m scripts.export_model
```

Eso baja el modelo por alias (no por path) a `models/production/` y deja un
`model_info.json` con la versión, el run de MLflow y el commit. Con eso se
puede ir de la imagen al run que generó el modelo. La API lo carga con
`MODEL_URI=/app/models/production`, que ya viene en el Dockerfile.

Para levantar todo en local (API, Prometheus y Grafana):

```
docker compose up -d --build
```

- API: http://localhost:8000/docs
- Métricas: http://localhost:8000/metrics/
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (dashboard "Churn API")

## CI/CD

`.github/workflows/ci.yml` corre en cada push a main y en cada pull request:
checkout, instala dependencias, pytest y docker build. Si fallan los tests no
se arma la imagen.

Cuando se sube un tag de versión (`v1.0.0`) además publica la imagen en GHCR
con tags explícitos: `1.0.0`, `1.0` y `sha-<commit>`. No uso latest, así
siempre se sabe qué versión está corriendo.

Para sacar una versión nueva:

```
git tag v1.0.1
git push origin v1.0.1
```

## Deployment

En el host Linux con Docker Engine y Docker Compose:

```
echo <token> | docker login ghcr.io -u <usuario> --password-stdin
git clone https://github.com/LucasDugoIstea/customer-churn-ml.git
cd customer-churn-ml
docker compose pull
docker compose up -d
curl http://localhost:8000/health
```

El token es un Personal Access Token de GitHub con `read:packages`. No va en el
repo. La versión de la imagen se elige con `APP_VERSION` en un `.env` al lado
del compose (si no está, usa 1.0.0).

### Runbook

| Qué | Comando |
|---|---|
| Levantar | `docker compose up -d` |
| Estado | `docker compose ps` |
| Logs | `docker compose logs` (solo la API: `docker compose logs -f api`) |
| Detener | `docker compose down` |
| Actualizar | `docker compose pull && docker compose up -d` |

Para volver a una versión anterior: `APP_VERSION=1.0.0` en el `.env` y
actualizar.

## Monitoreo

### Logs

Cada request tiene un request_id que vuelve en el header `X-Request-ID` y en la
respuesta de /predict. En los logs queda el inicio del servicio con la versión
del modelo, cada request con método, path, status y duración, cada predicción
con request_id, versión, probabilidad, riesgo y latencia, y los errores con su
traceback. Si un cliente reporta un error, con el request_id se busca:

```
docker compose logs api | grep <request_id>
```

### Prometheus y Grafana

La API expone `/metrics/` con prometheus-client. Prometheus la lee cada 5
segundos y Grafana ya arranca con el dashboard.

Para generar tráfico real se manda el lote de scoring a la API, cliente por
cliente (100 pedidos). Solo usa la librería estándar de Python:

```
python3 -m scripts.send_batch
```

Con el modelo actual da 37 LOW, 27 MEDIUM y 36 HIGH.

| Métrica | Tipo | Para qué |
|---|---|---|
| http_requests_total | Counter | requests por endpoint y status |
| http_request_duration_seconds | Histogram | duración de cada request |
| ml_predictions_total | Counter | predicciones por versión de modelo y riesgo |
| ml_prediction_latency_seconds | Histogram | tiempo de la inferencia |
| ml_prediction_score | Histogram | distribución de la probabilidad |

Queries que uso:

```
# servicio caído
up{job="churn-api"} == 0

# predicciones por segundo
rate(ml_predictions_total[5m])

# predicciones por versión del modelo
sum by (model_version) (rate(ml_predictions_total[5m]))

# p95 de latencia
histogram_quantile(0.95, rate(ml_prediction_latency_seconds_bucket[5m]))

# errores HTTP 5xx
sum(rate(http_requests_total{status=~"5.."}[5m]))

# cuántos clientes caen en cada riesgo
sum by (risk_level) (increase(ml_predictions_total[1h]))
```

Las tres primeras situaciones (servicio caído, errores 5xx y latencia alta)
están como alertas en `monitoring/alerts.yml` y se ven en Prometheus > Alerts.

### Drift con Evidently

Compara el histórico con el que se entrenó (7043 clientes) contra
`scoring_batch.csv`, un lote de 100 clientes que simula lo que llega en
producción. Va en un entorno aparte porque Evidently 0.6.7 (la versión de la
clase) no anda con el pandas de la API:

```
python3.12 -m venv .venv-monitoring
.venv-monitoring/bin/pip install -r monitoring/requirements.txt
.venv-monitoring/bin/python -m monitoring.drift_report
```

Deja `reports/drift/drift_report.html` y `reports/drift/drift_summary.json`.

Resultado: hay drift en 10 de 19 variables (53%).

| Variable | Histórico | Lote nuevo | Score |
|---|---|---|---|
| tenure (media) | 35.2 meses | 25.4 meses | 0.52 |
| MonthlyCharges (media) | 68.2 | 80.7 | 0.50 |
| InternetService = Fiber optic | 45% | 56% | 0.12 |
| OnlineSecurity = No | 45% | 66% | 0.16 |
| Contract = Month-to-month | 54% | 62% | 0.08 (sin drift) |

O sea, el lote nuevo son clientes más nuevos, que pagan más, con más fibra y
menos servicios de seguridad y soporte. Son justo las variables que más pesan
en el modelo para decir que alguien se va, así que es esperable que el modelo
marque más clientes en riesgo MEDIUM y HIGH.

Qué haría: no reentrenar de una. Primero investigar si el cambio es real (una
campaña de fibra, otro canal de venta) o si el lote está sesgado, porque son
solo 100 clientes. Después, cuando haya etiquetas de quién se fue de verdad,
medir recall y precisión sobre esos clientes. Si el recall baja del 0.70 que
tenía en test, ahí sí reentrenar con datos nuevos. Detectar drift no quiere
decir que el modelo ande mal, quiere decir que hay que mirarlo.

## Limitaciones

- MLflow y el remote de DVC quedan en local, no hay DagsHub. Quien clone el
  repo no puede hacer `dvc pull` ni ver los runs.
- El modelo va dentro de la imagen: para cambiar de modelo hay que exportar y
  sacar una versión nueva de la imagen.
- Grafana entra sin login, solo sirve para uso local.
- El drift se corre a mano y con un solo lote. En un caso real sería un job
  diario que compare la ventana del día contra la referencia.
- No hay etiquetas reales de producción, así que no se puede medir la
  performance del modelo en producción, solo el drift de los datos.
