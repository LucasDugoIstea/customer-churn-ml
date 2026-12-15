"""Reporte de drift con Evidently: datos de entrenamiento vs. lote de produccion.

    python -m monitoring.drift_report

Reference: el historico con el que se entreno el modelo.
Current:   data/raw/scoring_batch.csv, el lote que simula clientes nuevos que
           llegan a la API en produccion.

Deja dos cosas en reports/drift/:
- drift_report.html para abrir en el navegador
- drift_summary.json con el resultado por variable, para leerlo sin abrir el HTML

Detectar drift no dispara un reentrenamiento: es una senal para investigar
(ver README, seccion Monitoreo).
"""

import json
import logging

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CURRENT_PATH = config.DATA_DIR / "raw" / "scoring_batch.csv"
OUT_DIR = config.REPORT_DIR / "drift"


def preparar(df):
    """Mismo arreglo de TotalCharges que en el entrenamiento: texto a numero."""
    df = df[config.FEATURES].copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def main():
    reference = preparar(pd.read_csv(config.RAW_DATA_PATH))
    current = preparar(pd.read_csv(CURRENT_PATH))
    logger.info("Reference: %d filas. Current: %d filas", len(reference), len(current))

    mapping = ColumnMapping(
        numerical_features=[c for c in config.NUMERIC_FEATURES if c != "SeniorCitizen"],
        categorical_features=config.CATEGORICAL_FEATURES + ["SeniorCitizen"],
    )
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report.save_html(str(OUT_DIR / "drift_report.html"))

    resultado = report.as_dict()["metrics"]
    general = resultado[0]["result"]
    columnas = resultado[1]["result"]["drift_by_columns"]
    resumen = {
        "filas_reference": len(reference),
        "filas_current": len(current),
        "dataset_drift": general["dataset_drift"],
        "share_drifted_columns": round(general["share_of_drifted_columns"], 3),
        "columnas": {
            c: {
                "drift": v["drift_detected"],
                "test": v["stattest_name"],
                "score": round(v["drift_score"], 4),
            }
            for c, v in sorted(columnas.items(), key=lambda kv: kv[1]["drift_score"])
        },
    }
    with open(OUT_DIR / "drift_summary.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    con_drift = [c for c, v in resumen["columnas"].items() if v["drift"]]
    logger.info("Drift en el dataset: %s (%.0f%% de las columnas)",
                general["dataset_drift"], 100 * general["share_of_drifted_columns"])
    logger.info("Columnas con drift: %s", ", ".join(con_drift) or "ninguna")


if __name__ == "__main__":
    main()
