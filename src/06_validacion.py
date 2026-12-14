"""Etapa 6: validación expansiva por años; selección por MAE de validación."""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, cross_val_score
from config import PROC, TAB, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN, DPTO_FOCO
from pipeline import crear_modelo
from metricas import evaluar, SCORER_MAE

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
train = df[df.anio.le(ANIO_FIN_TRAIN)].reset_index(drop=True)
test = df[df.anio.gt(ANIO_FIN_TRAIN)].reset_index(drop=True)
assert train.periodo.max() < test.periodo.min()
# %%
anios_val = [ANIO_FIN_TRAIN - 2, ANIO_FIN_TRAIN - 1, ANIO_FIN_TRAIN]
cv = []
for a in anios_val:
    tr = np.flatnonzero(train.anio.lt(a))
    val = np.flatnonzero(train.anio.eq(a))
    assert train.iloc[tr].periodo.max() < train.iloc[val].periodo.min()
    cv.append((tr, val))
filas = []
for alg, params in [("Ridge", {"alpha": 1.0}), ("HistGradientBoosting", {})]:
    mae = -cross_val_score(crear_modelo(alg, **params), train[COLS_X], train[OBJETIVO], cv=cv, scoring=SCORER_MAE)
    filas.append({"modelo": alg, **{f"mae_{a}": float(m) for a, m in zip(anios_val, mae)},
                  "mae_promedio": float(mae.mean()), "mae_desv": float(mae.std())})
pd.DataFrame(filas).to_csv(TAB / "validacion_cv_temporal.csv", index=False)
print(pd.DataFrame(filas).round(4).to_string(index=False))
# %%
# Se incluye la configuración base para que el ajuste no sea peor por construcción
# en la media de CV. Las cinco búsquedas jamás reciben los casos de prueba.
grid = [
    {"regressor__reg__learning_rate": [.1], "regressor__reg__max_depth": [None],
     "regressor__reg__max_iter": [100]},
    {"regressor__reg__learning_rate": [.05, .1], "regressor__reg__max_depth": [6, 10],
     "regressor__reg__max_iter": [160]},
]
gs = GridSearchCV(crear_modelo("HistGradientBoosting"), grid, cv=cv,
                  scoring=SCORER_MAE, n_jobs=1, refit=True, error_score="raise")
gs.fit(train[COLS_X], train[OBJETIVO])
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]].assign(
    mae_cv=lambda d: -d.mean_test_score).to_csv(TAB / "busqueda_hiperparametros.csv", index=False)
ridge_cv = filas[0]["mae_promedio"]
if ridge_cv < -gs.best_score_:
    final = crear_modelo("Ridge", alpha=1.0).fit(train[COLS_X], train[OBJETIVO])
    alg, params, mae_cv = "Ridge", {"alpha": 1.0}, ridge_cv
else:
    final = gs.best_estimator_
    alg, params, mae_cv = "HistGradientBoosting", {k.split("__")[-1]: v for k, v in gs.best_params_.items()}, float(-gs.best_score_)
# %%
pred = final.predict(test[COLS_X])
puno = test.dpto.eq(DPTO_FOCO)
out = {"modelo_final": alg, "mejores_parametros": params, "mae_cv": mae_cv,
       "entrenamiento": {"n": len(train), "fin_anio": ANIO_FIN_TRAIN},
       "prueba": {"n": len(test), "n_puno": int(puno.sum()), "horizonte": "un mes, con rezagos observados"},
       "prueba_peru": evaluar(test[OBJETIVO], pred),
       "prueba_puno": evaluar(test.loc[puno, OBJETIVO], pred[puno]),
       "sklearn": sklearn.__version__}
with open(TAB / "resultado_final.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
joblib.dump(final, MODELOS / "pipeline_final.joblib")
