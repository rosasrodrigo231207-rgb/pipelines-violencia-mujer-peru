"""Etapa 8: comparación por 26 categorías territoriales originales de SIDPOL."""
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
from config import PROC, TAB, FIG, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN, DPTO_FOCO
from metricas import evaluar, wape

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
test = df[df.anio.gt(ANIO_FIN_TRAIN)].reset_index(drop=True)
mod = joblib.load(MODELOS / "pipeline_final.joblib")
test["pred"] = mod.predict(test[COLS_X])
test["base"] = test["lag1"]
filas = []
# %%
for d, g in test.groupby("dpto"):
    tot = g.groupby(["anio", "mes"])[[OBJETIVO, "pred", "base"]].sum()
    m, b = evaluar(g[OBJETIVO], g.pred), evaluar(g[OBJETIVO], g.base)
    real = g[OBJETIVO].sum()
    filas.append({"departamento": d, "distritos": g.ubigeo.nunique(), "n": len(g),
                  "denuncias_reales": int(real),
                  "MAE_modelo": m["MAE"], "MAE_repetir_mes": b["MAE"],
                  "RMSE_modelo": m["RMSE"], "RMSE_repetir_mes": b["RMSE"],
                  "mejora_%": 100 * (b["MAE"] - m["MAE"]) / b["MAE"] if b["MAE"] else np.nan,
                  "WAPE_dist_%": m["WAPE_%"], "WAPE_dist_base_%": b["WAPE_%"],
                  "WAPE_dpto_mensual_%": wape(tot[OBJETIVO], tot.pred),
                  "WAPE_dpto_base_%": wape(tot[OBJETIVO], tot.base),
                  "sesgo_%": 100 * (g.pred.sum() - real) / real if real else np.nan})
r = pd.DataFrame(filas).sort_values("WAPE_dpto_mensual_%").reset_index(drop=True)
r["ranking_WAPE_dpto"] = r.index + 1
r.to_csv(TAB / "resultados_por_departamento.csv", index=False)
print(r.round(2).to_string(index=False))
# %%
v = r.sort_values("WAPE_dpto_mensual_%", ascending=False)
col = ["#B45339" if d == DPTO_FOCO else "#8D99AE" for d in v.departamento]
fig, ax = plt.subplots(figsize=(8.5, 8))
ax.barh(v.departamento, v["WAPE_dpto_mensual_%"], color=col, label="Pipeline")
ax.scatter(v["WAPE_dpto_base_%"], v.departamento, marker="|", s=100, color="#111827", label="Referencia")
ax.set(xlabel="WAPE del total mensual (%) — menor es mejor", title="Categorías territoriales SIDPOL: modelo frente a referencia")
ax.legend(); ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "wape_por_departamento.png", dpi=160); plt.close(fig)
# %%
v = r.sort_values("mejora_%")
col = ["#B45339" if d == DPTO_FOCO else "#2A6F97" if m > 0 else "#8D99AE"
       for d, m in zip(v.departamento, v["mejora_%"])]
fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(v.departamento, v["mejora_%"], color=col)
ax.axvline(0, color="black", lw=.8)
ax.set(xlabel="Reducción del MAE frente a lag1 (%)", title="Mejora del pipeline por categoría territorial")
ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "mejora_vs_referencia_por_departamento.png", dpi=160); plt.close(fig)
