"""Configuracion comun del proyecto."""
from pathlib import Path

try:
    RAIZ = Path(__file__).resolve().parents[1]
except NameError:        # celdas en Positron
    _c = Path.cwd()
    RAIZ = _c.parent if _c.name == "src" else _c
RAW = RAIZ / "data" / "raw"
INTERIM = RAIZ / "data" / "interim"
PROC = RAIZ / "data" / "processed"
FIG = RAIZ / "results" / "figures"
TAB = RAIZ / "results" / "tables"
MODELOS = RAIZ / "models"
for _d in (INTERIM, PROC, FIG, TAB, MODELOS):
    _d.mkdir(parents=True, exist_ok=True)

SEMILLA = 42            # una sola semilla: resultados reproducibles
ANIO_FIN_TRAIN = 2024   # entrenamiento 2018-2024; prueba 2025-2026
DPTO_FOCO = "PUNO"

# columnas del conjunto de modelado
NUM_LAGS = ["lag1", "lag2", "lag12", "media3"]
COLS_X = NUM_LAGS + ["anio", "mes", "dpto", "ubigeo"]
OBJETIVO = "cantidad"
