"""Etapa 9 - Resultados por departamento: los 26 departamentos, con Puno resaltado.

Pregunta: el mismo pipeline, entrenado con todo el pais, pronostica igual de bien en cada
departamento? Se compara con la referencia simple (repetir el mes anterior).
Medidas (prueba 2025-2026):
  MAE        error medio por distrito y mes
  WAPE_dist  error total sobre denuncias reales, a nivel distrito (%)
  WAPE_dpto  igual, pero sobre el total mensual del departamento (%)
  mejora_%   cuanto baja el MAE frente a repetir el mes anterior
"""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import PROC, TAB, FIG, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN, DPTO_FOCO
from metricas import wape

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
test = df[df["anio"] > ANIO_FIN_TRAIN].reset_index(drop=True)
mod = joblib.load(MODELOS / "pipeline_final.joblib")
test["pred"] = np.clip(mod.predict(test[COLS_X]), 0, None)
test["base"] = test["lag1"].fillna(0)

filas = []
for d, g in test.groupby("dpto"):
    tot = g.groupby(["anio", "mes"])[[OBJETIVO, "pred"]].sum()
    mae_m = (g[OBJETIVO] - g["pred"]).abs().mean()
    mae_b = (g[OBJETIVO] - g["base"]).abs().mean()
    filas.append({"departamento": d, "distritos": g["ubigeo"].nunique(),
                  "denuncias_reales": int(g[OBJETIVO].sum()),
                  "MAE_modelo": mae_m, "MAE_repetir_mes": mae_b,
                  "mejora_%": 100 * (mae_b - mae_m) / mae_b,
                  "WAPE_dist_%": wape(g[OBJETIVO], g["pred"]),
                  "WAPE_dpto_mensual_%": wape(tot[OBJETIVO], tot["pred"])})
r = pd.DataFrame(filas).sort_values("WAPE_dpto_mensual_%").reset_index(drop=True)
r["ranking_WAPE_dpto"] = r.index + 1
r.to_csv(TAB / "resultados_por_departamento.csv", index=False)
print(r.round(2).to_string(index=False))
n = len(r)
p = r[r["departamento"] == DPTO_FOCO].iloc[0]
print(f"\nPuno: puesto {int(p['ranking_WAPE_dpto'])} de {n} (1 = menor error mensual del departamento)")
print("Departamentos donde el modelo NO mejora a repetir el mes anterior (MAE):",
      r.loc[r["mejora_%"] <= 0, "departamento"].tolist())

# %%
# figura 1: error mensual del total de cada departamento
v = r.sort_values("WAPE_dpto_mensual_%", ascending=False)
col = ["#c8553d" if d == DPTO_FOCO else "#8d99ae" for d in v["departamento"]]
fig, ax = plt.subplots(figsize=(7.5, 7))
ax.barh(v["departamento"], v["WAPE_dpto_mensual_%"], color=col)
ax.set_xlabel("error del total mensual del departamento (WAPE, %) - menor es mejor")
ax.set_title("Pronostico por departamento (prueba 2025-2026)\nPuno en rojo")
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "wape_por_departamento.png", dpi=150)
plt.close(fig)

# %%
# figura 2: mejora del modelo sobre la referencia simple
v = r.sort_values("mejora_%")
col = ["#c8553d" if d == DPTO_FOCO else ("#2a6f97" if m > 0 else "#8d99ae")
       for d, m in zip(v["departamento"], v["mejora_%"])]
fig, ax = plt.subplots(figsize=(7.5, 7))
ax.barh(v["departamento"], v["mejora_%"], color=col)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("mejora del MAE frente a repetir el mes anterior (%)")
ax.set_title("Donde el pipeline mejora a la referencia simple\nPuno en rojo")
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "mejora_vs_referencia_por_departamento.png", dpi=150)
plt.close(fig)
