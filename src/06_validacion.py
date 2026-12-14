"""Etapa 6 - Validacion y ajuste dentro del pipeline (validacion cruzada temporal).

Ventana expansiva: se entrena con los anios anteriores y se valida en el siguiente
(valida 2022, 2023 y 2024). La prueba final 2025-2026 no se toca hasta el final.
"""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from config import PROC, TAB, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN
from pipeline import crear_modelo
from metricas import evaluar

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
train = df[df["anio"] <= ANIO_FIN_TRAIN].reset_index(drop=True)
test = df[df["anio"] > ANIO_FIN_TRAIN].reset_index(drop=True)

# %%
# pliegues temporales
cv = []
for anio_val in (2022, 2023, 2024):
    cv.append((np.where(train["anio"] < anio_val)[0], np.where(train["anio"] == anio_val)[0]))

# %%
# 1) validacion cruzada temporal con parametros por defecto
filas = []
for alg, params in [("Ridge", {"alpha": 1.0}), ("HistGradientBoosting", {})]:
    mae = -cross_val_score(crear_modelo(alg, **params), train[COLS_X], train[OBJETIVO],
                           cv=cv, scoring="neg_mean_absolute_error")
    filas.append({"modelo": alg, "mae_2022": mae[0], "mae_2023": mae[1],
                  "mae_2024": mae[2], "mae_promedio": mae.mean(), "mae_desv": mae.std()})
pd.DataFrame(filas).to_csv(TAB / "validacion_cv_temporal.csv", index=False)
print(pd.DataFrame(filas).round(4).to_string(index=False))

# %%
# 2) busqueda de hiperparametros DENTRO del pipeline
grid = {"regressor__reg__learning_rate": [0.05, 0.1],
        "regressor__reg__max_depth": [6, 10],
        "regressor__reg__max_iter": [300]}
gs = GridSearchCV(crear_modelo("HistGradientBoosting"), grid, cv=cv,
                  scoring="neg_mean_absolute_error", n_jobs=1, refit=True)
gs.fit(train[COLS_X], train[OBJETIVO])
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]] \
    .assign(mae_cv=lambda d: -d["mean_test_score"]).to_csv(TAB / "busqueda_hiperparametros.csv", index=False)
print("mejores parametros:", gs.best_params_, "MAE CV:", round(-gs.best_score_, 4))

# %%
# 3) evaluacion final (unica vez) en 2025-2026
pred = gs.predict(test[COLS_X])
final = evaluar(test[OBJETIVO], pred)
es_puno = (test["dpto"] == "PUNO").values
final_puno = evaluar(test[OBJETIVO][es_puno], pred[es_puno])
out = {"mejores_parametros": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},
       "mae_cv": -gs.best_score_, "prueba_peru": final, "prueba_puno": final_puno}
json.dump(out, open(TAB / "resultado_final.json", "w"), indent=2, default=float)
print(json.dumps(out, indent=2, default=float))
joblib.dump(gs.best_estimator_, MODELOS / "pipeline_final.joblib")
