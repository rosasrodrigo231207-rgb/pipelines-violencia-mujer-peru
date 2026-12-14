"""Etapa 7: importancia por permutación, distritos y serie mensual de Puno."""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from config import PROC, TAB, FIG, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN, DPTO_FOCO, SEMILLA
from metricas import evaluar, SCORER_MAE

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
test = df[df.anio.gt(ANIO_FIN_TRAIN)].reset_index(drop=True)
mod = joblib.load(MODELOS / "pipeline_final.joblib")
test["pred"] = mod.predict(test[COLS_X])
test["referencia_lag1"] = test["lag1"]
# %%
# Importancia predictiva (NO causal). Variables correlacionadas pueden compartir importancia.
muestra = test.sample(min(10000, len(test)), random_state=SEMILLA)
pi = permutation_importance(mod, muestra[COLS_X], muestra[OBJETIVO], n_repeats=5,
                            scoring=SCORER_MAE, random_state=SEMILLA, n_jobs=1)
imp = pd.DataFrame({"variable": COLS_X, "aumento_MAE": pi.importances_mean,
                    "desv_MAE": pi.importances_std}).sort_values("aumento_MAE")
imp.to_csv(TAB / "importancia_permutacion.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(imp.variable, imp.aumento_MAE, xerr=imp.desv_MAE, color="#2A6F97", capsize=3)
ax.set(xlabel="Aumento del MAE al permutar (media ± desviación)", title="Importancia predictiva en prueba temporal")
fig.tight_layout(); fig.savefig(FIG / "importancia_permutacion.png", dpi=160); plt.close(fig)
print(imp.round(4).to_string(index=False))
# %%
# UBIGEO, no nombre: dos distritos pueden llamarse igual.
puno = test[test.dpto.eq(DPTO_FOCO)]
filas = []
for cod, g in puno.groupby("ubigeo"):
    filas.append({"ubigeo": cod, "prov": g.prov.iloc[0], "dist": g.dist.iloc[0],
                  "n": len(g), **evaluar(g[OBJETIVO], g.pred),
                  "denuncias_reales": int(g[OBJETIVO].sum()), "denuncias_predichas": float(g.pred.sum())})
pd.DataFrame(filas).sort_values("denuncias_reales", ascending=False).head(10).to_csv(
    TAB / "puno_top10_distritos.csv", index=False)
# %%
serie = puno.groupby(["anio", "mes"])[[OBJETIVO, "pred", "referencia_lag1"]].sum().reset_index()
serie["fecha"] = pd.to_datetime(dict(year=serie.anio, month=serie.mes, day=1))
serie.to_csv(TAB / "puno_serie_real_vs_predicho.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(serie.fecha, serie[OBJETIVO], marker="o", label="Observado", color="#B45339")
ax.plot(serie.fecha, serie.pred, marker="s", label="Pipeline", color="#2A6F97")
ax.plot(serie.fecha, serie.referencia_lag1, linestyle="--", label="Referencia lag1", color="#64748B")
ax.set(ylabel="Denuncias registradas en distritos evaluables", title="Puno: evaluación mensual a un paso")
ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
fig.savefig(FIG / "puno_real_vs_pred.png", dpi=160); plt.close(fig)
print("Total mensual Puno:", evaluar(serie[OBJETIVO], serie.pred))
print("Referencia total mensual Puno:", evaluar(serie[OBJETIVO], serie.referencia_lag1))
