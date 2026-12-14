"""Etapa 9: pronostica el mes siguiente al último registro disponible.

Se reentrena con todos los meses elegibles, DESPUÉS de cerrar la evaluación.
El rango empírico usa cuantiles de los errores retrospectivos en prueba,
no es un intervalo de confianza ni una garantía de cobertura.
"""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import json
import joblib
import numpy as np
import pandas as pd
from config import PROC, TAB, MODELOS, COLS_X, OBJETIVO, ANIO_FIN_TRAIN
from pipeline import crear_modelo
from variables import agregar_rezagos

panel = pd.read_csv(PROC / "panel_distrito_mes.csv", dtype={"ubigeo": str})
df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
with open(TAB / "resultado_final.json", encoding="utf-8") as f:
    info = json.load(f)
# %%
futuro = panel.loc[panel.periodo.eq(panel.periodo.max())].copy()
futuro["periodo"] += 1
futuro["anio"] = (futuro.periodo - 1) // 12
futuro["mes"] = (futuro.periodo - 1) % 12 + 1
futuro["cantidad"] = np.nan
futuro["elegible_pronostico"] = 1
futuro["registro_observado"] = 0
con_futuro = agregar_rezagos(pd.concat([panel, futuro], ignore_index=True))
X_fut = con_futuro.loc[con_futuro.periodo.eq(futuro.periodo.iloc[0])].copy()
assert X_fut.cantidad.isna().all() and X_fut.lag1.notna().all()

modelo_operativo = crear_modelo(info["modelo_final"], **info["mejores_parametros"])
modelo_operativo.fit(df[COLS_X], df[OBJETIVO])
X_fut["pronostico"] = modelo_operativo.predict(X_fut[COLS_X])
# %%
# Rango de residuos retrospectivos según magnitud de la predicción.
# Las etiquetas de prueba no se emplearon para seleccionar el modelo.
retro = df[df.anio.gt(ANIO_FIN_TRAIN)].copy()
mod_eval = joblib.load(MODELOS / "pipeline_final.joblib")
retro["pred"] = mod_eval.predict(retro[COLS_X])
retro["residuo"] = retro.cantidad - retro.pred
bins = [-np.inf, 1, 5, 20, 100, np.inf]
retro["tramo"] = pd.cut(retro.pred, bins=bins, labels=False)
X_fut["tramo"] = pd.cut(X_fut.pronostico, bins=bins, labels=False)
q_global = retro.residuo.quantile([.1, .9]).to_numpy()
rangos = {}
for tramo, g in retro.groupby("tramo"):
    rangos[tramo] = g.residuo.quantile([.1, .9]).to_numpy() if len(g) >= 100 else q_global
limites = np.array([rangos.get(t, q_global) for t in X_fut.tramo])
X_fut["rango_empirico_p10"] = np.maximum(0, X_fut.pronostico + limites[:, 0])
X_fut["rango_empirico_p90"] = np.maximum(0, X_fut.pronostico + limites[:, 1])
cols = ["anio", "mes", "ubigeo", "dpto", "prov", "dist", "lag1", "pronostico",
        "rango_empirico_p10", "rango_empirico_p90"]
X_fut[cols].sort_values(["dpto", "ubigeo"]).to_csv(TAB / "pronostico_distritos_mes_siguiente.csv", index=False)
# No sumar límites distritales como si constituyeran un intervalo departamental.
res = X_fut.groupby(["anio", "mes", "dpto"], as_index=False).agg(
    distritos=("ubigeo", "nunique"), pronostico=("pronostico", "sum"))
res.to_csv(TAB / "pronostico_departamentos_mes_siguiente.csv", index=False)
joblib.dump(modelo_operativo, MODELOS / "pipeline_operativo.joblib")
print(res.round(2).to_string(index=False))
