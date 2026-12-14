"""Etapa 5: experimento didáctico de fuga frente a pipeline correcto.

Los escenarios temporales usan exactamente las mismas filas de prueba.
Ingenuo: llama fit/transform sobre todos los datos, incluido y de prueba
(en el encoder supervisado). Es una demostración deliberadamente inválida.
Pipeline: fit_transform cronológico en entrenamiento y transform en prueba.
La partición aleatoria también mezcla el pasado con el futuro; se informa aparte.
"""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from config import PROC, TAB, FIG, COLS_X, OBJETIVO, SEMILLA, ANIO_FIN_TRAIN, DPTO_FOCO
from pipeline import crear_modelo, crear_preprocesador, crear_regresor, inversa_no_negativa
from metricas import evaluar

df = pd.read_csv(PROC / "modelado.csv", dtype={"ubigeo": str})
ALGS = {"Ridge": {"alpha": 1.0}, "HistGradientBoosting": {}}
filas = []

def registrar(escenario, alg, indices, pred):
    real = df.iloc[indices][OBJETIVO].to_numpy()
    es_puno = df.iloc[indices].dpto.eq(DPTO_FOCO).to_numpy()
    for zona, mask in [("Peru", np.ones(len(indices), dtype=bool)), ("Puno", es_puno)]:
        filas.append({"escenario": escenario, "modelo": alg, "ambito": zona,
                      "n": int(mask.sum()), **evaluar(real[mask], np.asarray(pred)[mask])})

# %%
# Demostración MALA: todas las etiquetas, incluso las de prueba, contaminan el mapa.
prep_malo = crear_preprocesador()
Z = prep_malo.fit(df[COLS_X], np.log1p(df[OBJETIVO])).transform(df[COLS_X])

def ingenuo(alg, params, tr, te):
    reg = crear_regresor(alg, **params)
    reg.fit(Z[tr], np.log1p(df.iloc[tr][OBJETIVO]))
    return inversa_no_negativa(reg.predict(Z[te]))

idx = np.arange(len(df))
tr, te = train_test_split(idx, test_size=.2, random_state=SEMILLA)
for alg, params in ALGS.items():
    registrar("1. Ingenuo aleatorio (fuga)", alg, te, ingenuo(alg, params, tr, te))
# %%
tr_t = idx[df.anio.le(ANIO_FIN_TRAIN).to_numpy()]
te_t = idx[df.anio.gt(ANIO_FIN_TRAIN).to_numpy()]
assert df.iloc[tr_t].periodo.max() < df.iloc[te_t].periodo.min()
for alg, params in ALGS.items():
    registrar("2. Ingenuo temporal (fuga)", alg, te_t, ingenuo(alg, params, tr_t, te_t))
    modelo = crear_modelo(alg, **params).fit(df.iloc[tr_t][COLS_X], df.iloc[tr_t][OBJETIVO])
    registrar("3. Pipeline temporal", alg, te_t, modelo.predict(df.iloc[te_t][COLS_X]))
# %%
prueba = df.iloc[te_t]
registrar("0. Referencia", "Repetir mes anterior (lag1)", te_t, prueba.lag1.to_numpy())
registrar("0. Referencia", "Mismo mes año anterior (lag12, respaldo lag1)", te_t,
          prueba.lag12.fillna(prueba.lag1).to_numpy())
res = pd.DataFrame(filas)
res.to_csv(TAB / "comparacion_escenarios.csv", index=False)
print(res.round(3).to_string(index=False))
# %%
v = res[(res.ambito == "Peru") & ~res.escenario.str.startswith("1")].copy()
v["etiqueta"] = v.escenario.str[:2] + " " + v.modelo.str.replace(" (lag12, respaldo lag1)", "", regex=False)
v = v.sort_values("MAE")
fig, ax = plt.subplots(figsize=(10, 4.5))
cols = ["#9CA3AF" if e.startswith("0") else "#B45339" if e.startswith("2") else "#2A6F97" for e in v.etiqueta]
bars = ax.barh(v.etiqueta, v.MAE, color=cols)
ax.bar_label(bars, fmt="%.3f", padding=3)
ax.invert_yaxis(); ax.set(xlabel="MAE por distrito-mes (menor es mejor)",
                          title="Misma prueba temporal: fuga deliberada frente al pipeline")
ax.set_xlim(0, v.MAE.max() * 1.18)
fig.tight_layout(); fig.savefig(FIG / "comparacion_mae.png", dpi=160); plt.close(fig)
