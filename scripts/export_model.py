"""Exporta el modelo de production del registry a models/production/.

    python -m scripts.export_model

La imagen de Docker no tiene acceso al mlflow.db local (ni a DagsHub sin
credenciales), asi que el modelo que va a produccion se baja del registry a una
carpeta y esa carpeta viaja dentro de la imagen.

Se baja siempre por alias, no por path: lo que se exporta es lo que el registry
dice que es production. Junto al modelo queda model_info.json con el nombre, la
version, el run y el commit, para que la API pueda decir que version esta
respondiendo y se pueda volver al run de MLflow que lo genero.
"""

import json
import logging
import shutil

import mlflow
from mlflow.tracking import MlflowClient

from src import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EXPORT_DIR = config.BASE_DIR / "models" / "production"


def main():
    mlflow.set_tracking_uri(config.tracking_uri())
    client = MlflowClient()
    mv = client.get_model_version_by_alias(config.REGISTERED_MODEL, config.DEFAULT_MODEL_ALIAS)
    model_uri = "models:/%s@%s" % (config.REGISTERED_MODEL, config.DEFAULT_MODEL_ALIAS)

    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=str(EXPORT_DIR))

    run = client.get_run(mv.run_id)
    info = {
        "name": config.REGISTERED_MODEL,
        "version": str(mv.version),
        "alias": config.DEFAULT_MODEL_ALIAS,
        "run_id": mv.run_id,
        "run_name": run.info.run_name,
        "git_commit": run.data.tags.get("git_commit", ""),
        "roc_auc": run.data.metrics.get("roc_auc"),
    }
    with open(EXPORT_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    logger.info("Exportado %s version %s a %s", info["name"], info["version"], EXPORT_DIR)


if __name__ == "__main__":
    main()
