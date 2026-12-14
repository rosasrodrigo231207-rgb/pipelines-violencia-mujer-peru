"""Etapa 5b - Modelado: enfoque ingenuo (con fuga) frente a pipeline.

Escenarios (cada uno con Ridge y con HistGradientBoosting):
 1. Ingenuo + division aleatoria 80/20: preprocesa TODO el conjunto antes de dividir.
 2. Ingenuo + division temporal: igual, pero se prueba en 2025-2026.
 3. Pipeline + division temporal: el preprocesamiento se ajusta solo con 2018-2024.
2 y 3 usan la misma prueba (2025-2026): la unica diferencia es la fuga.
Referencias sin modelo: repetir el mes anterior (lag1) y el mismo mes del anio anterior.
"""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from config import PROC, TAB, FIG, COLS_X, OBJETIVO, SEMILLA, ANIO_FIN_TRAIN, DPTO_FOCO
from pipeline import crear_modelo, crear_preprocesador
from metricas import evaluar

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
ALGS = {"Ridge": {"alpha": 1.0}, "HistGradientBoosting": {}}
filas = []


def registrar(escenario, alg, y, pred, mascara_puno=None):
    m = evaluar(y, pred)
    filas.append({"escenario": escenario, "modelo": alg, "ambito": "Peru", **m})
    if mascara_puno is not None:
        filas.append({"escenario": escenario, "modelo": alg, "ambito": "Puno",
                      **evaluar(y[mascara_puno], np.asarray(pred)[mascara_puno])})


def ajustar_ingenuo(alg, X_tr_idx, X_te_idx):
    """Preprocesa TODO el conjunto (fuga) y luego ajusta el modelo."""
    prep = crear_preprocesador(escalar=True)
    Z = prep.fit_transform(df[COLS_X], np.log1p(df[OBJETIVO]))   # <- usa tambien la prueba
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    reg = Ridge(**ALGS[alg]) if alg == "Ridge" else HistGradientBoostingRegressor(random_state=SEMILLA)
    reg.fit(Z[X_tr_idx], np.log1p(df[OBJETIVO].values[X_tr_idx]))
    return np.expm1(reg.predict(Z[X_te_idx]))


# %%
# --- 1. ingenuo + aleatorio
idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=0.2, random_state=SEMILLA)
for alg in ALGS:
    p = ajustar_ingenuo(alg, tr, te)
    y = df[OBJETIVO].values[te]
    registrar("1. Ingenuo, division aleatoria", alg, y, p, (df["dpto"].values[te] == DPTO_FOCO))

# %%
# --- 2 y 3. division temporal
tr_t = idx[(df["anio"] <= ANIO_FIN_TRAIN).values]
te_t = idx[(df["anio"] > ANIO_FIN_TRAIN).values]
y_te = df[OBJETIVO].values[te_t]
es_puno = (df["dpto"].values[te_t] == DPTO_FOCO)
for alg in ALGS:
    p = ajustar_ingenuo(alg, tr_t, te_t)
    registrar("2. Ingenuo, division temporal", alg, y_te, p, es_puno)
for alg, params in ALGS.items():
    mod = crear_modelo(alg, **params).fit(df.iloc[tr_t][COLS_X], df.iloc[tr_t][OBJETIVO])
    p = mod.predict(df.iloc[te_t][COLS_X])
    registrar("3. Pipeline, division temporal", alg, y_te, p, es_puno)

# %%
# --- referencias sin modelo (misma prueba temporal)
for nombre, col in [("Repetir mes anterior (lag1)", "lag1"), ("Mismo mes anio anterior (lag12)", "lag12")]:
    p = df.iloc[te_t][col].fillna(0).values
    registrar("0. Referencia", nombre, y_te, p, es_puno)

res = pd.DataFrame(filas)
res.to_csv(TAB / "comparacion_escenarios.csv", index=False)
print(res.round(3).to_string(index=False))

# %%
# figura: MAE en Peru por escenario
v = res[res["ambito"] == "Peru"].copy()
v["etiqueta"] = v["escenario"].str.slice(0, 2) + " " + v["modelo"]
v = v.sort_values("etiqueta")
fig, ax = plt.subplots(figsize=(8, 4))
cols = ["#8d99ae" if e.startswith("0") else "#c8553d" if e[0] in "12" else "#2a6f97"
        for e in v["etiqueta"]]
ax.barh(v["etiqueta"], v["MAE"], color=cols)
ax.invert_yaxis(); ax.set_xlabel("MAE (denuncias por distrito y mes) - menor es mejor")
ax.set_title("Ingenuo (rojo) frente a pipeline (azul)")
fig.tight_layout(); fig.savefig(FIG / "comparacion_mae.png", dpi=150)
plt.close(fig)
