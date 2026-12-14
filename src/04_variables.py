"""Etapa 4 - Variables: rezagos con informacion SOLO del pasado.

Problema: pronosticar cuantas denuncias tendra un distrito el mes siguiente.
lag1 = denuncias del mes anterior, lag2 = de dos meses antes, lag12 = del mismo
mes del anio anterior, media3 = promedio de los 3 meses anteriores.
Todas usan shift(1) o mas: ninguna mira el mes que se predice.
"""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import pandas as pd
from config import PROC

panel = pd.read_csv(PROC / "panel_distrito_mes.csv", dtype={"ubigeo": str})
panel = panel.sort_values(["ubigeo", "periodo"])
g = panel.groupby("ubigeo")["cantidad"]
panel["lag1"] = g.shift(1)
panel["lag2"] = g.shift(2)
panel["lag12"] = g.shift(12)
panel["media3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
panel.to_csv(PROC / "modelado.csv", index=False)
print(panel[["lag1", "lag2", "lag12", "media3"]].isna().mean().round(3).to_string())
print("filas:", len(panel))
