"""Etapa 4: variables construidas solo con meses anteriores a la predicción."""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import pandas as pd
from config import PROC, TAB
from variables import agregar_rezagos

panel = pd.read_csv(PROC / "panel_distrito_mes.csv", dtype={"ubigeo": str})
# %%
con_rezagos = agregar_rezagos(panel)
# El primer registro de un distrito sirve de historia; la predicción comienza al mes siguiente.
# No se aprende ni se evalúa sobre distritos aún no conocidos al origen del pronóstico.
modelo = con_rezagos.loc[con_rezagos["elegible_pronostico"].eq(1)].copy()
assert modelo["lag1"].notna().all()
modelo.to_csv(PROC / "modelado.csv", index=False)

cobertura = (con_rezagos.groupby("anio").agg(
    filas_panel=("cantidad", "size"), denuncias_totales=("cantidad", "sum"),
    filas_elegibles=("elegible_pronostico", "sum")))
cobertura["denuncias_elegibles"] = modelo.groupby("anio")["cantidad"].sum()
cobertura["denuncias_no_evaluables"] = cobertura["denuncias_totales"] - cobertura["denuncias_elegibles"]
cobertura.to_csv(TAB / "cobertura_modelado.csv")
print(cobertura.to_string())
print("\nProporción de rezagos faltantes:")
print(modelo[["lag1", "lag2", "lag12", "media3"]].isna().mean().round(3).to_string())
