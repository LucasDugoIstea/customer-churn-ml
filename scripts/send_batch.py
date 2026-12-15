"""Manda el lote de scoring a la API, cliente por cliente.

    python -m scripts.send_batch                       # a localhost:8000
    python -m scripts.send_batch http://<host>:8000    # a otro host

Sirve para generar trafico real y ver las metricas en Prometheus y Grafana.
Solo usa la libreria estandar, asi se puede correr en el host de deploy sin
instalar nada.
"""

import csv
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

BATCH = Path(__file__).resolve().parent.parent / "data" / "raw" / "scoring_batch.csv"


def main():
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
    riesgos = Counter()
    with open(BATCH, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            fila.pop("customerID")
            fila["SeniorCitizen"] = int(fila["SeniorCitizen"])
            fila["tenure"] = int(fila["tenure"])
            fila["MonthlyCharges"] = float(fila["MonthlyCharges"])
            fila["TotalCharges"] = float(fila["TotalCharges"]) if fila["TotalCharges"].strip() else None
            pedido = urllib.request.Request(
                url + "/predict", data=json.dumps(fila).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(pedido) as r:
                riesgos[json.load(r)["risk_level"]] += 1
    print("Enviados %d clientes. Riesgo: %s" % (sum(riesgos.values()), dict(riesgos)))


if __name__ == "__main__":
    main()
