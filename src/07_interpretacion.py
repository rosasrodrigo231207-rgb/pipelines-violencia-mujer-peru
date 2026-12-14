"""Etapa 8 - Interpretacion: importancia, distritos de Puno y serie mensual de Puno."""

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
from sklearn.inspection import permutation_importance
from config import PROC, TAB, FIG, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN, SEMILLA
from metricas import wape

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
test = df[df["anio"] > ANIO_FIN_TRAIN].reset_index(drop=True)
mod = joblib.load(MODELOS / "pipeline_final.joblib")
test["pred"] = np.clip(mod.predict(test[COLS_X]), 0, None)

# %%
# 1) importancia por permutacion (sobre las columnas originales)
muestra = test.sample(15000, random_state=SEMILLA)
pi = permutation_importance(mod, muestra[COLS_X], muestra[OBJETIVO], n_repeats=5,
                            scoring="neg_mean_absolute_error", random_state=SEMILLA, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=COLS_X).sort_values()
imp.rename("aumento_MAE").to_csv(TAB / "importancia_permutacion.csv")
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh(imp.index, imp.values, color="#2a6f97")
ax.set_xlabel("aumento del MAE al desordenar la variable")
ax.set_title("Importancia por permutacion (prueba 2025-2026)")
fig.tight_layout(); fig.savefig(FIG / "importancia_permutacion.png", dpi=150)
plt.close(fig)
print(imp.round(4).to_string())

def fila(g):
    e = (g[OBJETIVO] - g["pred"]).abs()
    return pd.Series({"MAE": e.mean(), "WAPE_%": wape(g[OBJETIVO], g["pred"]),
                      "denuncias_reales": g[OBJETIVO].sum(),
                      "denuncias_predichas": round(g["pred"].sum())})


# %%
# 2) Puno: distritos con mas denuncias
puno = test[test["dpto"] == "PUNO"]
por_dist = puno.groupby("dist").apply(fila, include_groups=False).sort_values("denuncias_reales", ascending=False)
por_dist.head(10).to_csv(TAB / "puno_top10_distritos.csv")
print(por_dist.head(10).round(3).to_string())

# %%
# 3) serie mensual de Puno: real frente a predicho
serie = puno.groupby(["anio", "mes"])[[OBJETIVO, "pred"]].sum().reset_index()
serie["fecha"] = pd.to_datetime(dict(year=serie["anio"], month=serie["mes"], day=1))
serie.to_csv(TAB / "puno_serie_real_vs_predicho.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(serie["fecha"], serie[OBJETIVO], marker="o", label="real", color="#c8553d")
ax.plot(serie["fecha"], serie["pred"], marker="s", label="pronostico", color="#2a6f97")
ax.set_ylabel("denuncias en Puno por mes"); ax.legend()
ax.set_title("Puno: real frente a pronostico (2025-2026)")
fig.tight_layout(); fig.savefig(FIG / "puno_real_vs_pred.png", dpi=150)
plt.close(fig)
print("MAE mensual Puno (total):", round(np.abs(serie[OBJETIVO] - serie['pred']).mean(), 2))
