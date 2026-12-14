"""Etapa 3 - Analisis exploratorio (EDA)."""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import PROC, FIG, TAB, DPTO_FOCO

panel = pd.read_csv(PROC / "panel_distrito_mes.csv", dtype={"ubigeo": str})
puno = panel[panel["dpto"] == DPTO_FOCO]

# %%
# tabla: denuncias por anio (Peru y Puno)
anual = (panel.groupby("anio")["cantidad"].sum().rename("peru").to_frame()
         .join(puno.groupby("anio")["cantidad"].sum().rename("puno")))
anual["meses_con_datos"] = panel.groupby("anio")["mes"].nunique()
anual.to_csv(TAB / "eda_denuncias_por_anio.csv")
print(anual.to_string())

# %%
# figura 1: denuncias por anio
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
anual["peru"].plot.bar(ax=ax[0], color="#2a6f97")
ax[0].set_title("Peru: denuncias por anio"); ax[0].set_xlabel(""); ax[0].set_ylabel("denuncias")
anual["puno"].plot.bar(ax=ax[1], color="#c8553d")
ax[1].set_title("Puno: denuncias por anio"); ax[1].set_xlabel("")
fig.text(0.5, -0.02, "2026 incluye hasta noviembre. Fuente: SIDPOL - MININTER",
         ha="center", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "eda_anual.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %%
# figura 2: distribucion de la variable objetivo
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.hist(panel["cantidad"].clip(upper=60), bins=61, color="#2a6f97")
ax.set_yscale("log")
ax.set_xlabel("denuncias por distrito y mes (recortado en 60)")
ax.set_ylabel("distritos-mes (escala log)")
ax.set_title("Muchos ceros y cola larga")
fig.tight_layout(); fig.savefig(FIG / "eda_distribucion.png", dpi=150)
plt.close(fig)

# %%
# figura 3: estacionalidad en Puno
est = puno.groupby("mes")["cantidad"].mean()
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(est.index, est.values, marker="o", color="#c8553d")
ax.set_xticks(range(1, 13)); ax.set_xlabel("mes")
ax.set_ylabel("denuncias promedio por distrito")
ax.set_title("Puno: patron mensual")
fig.tight_layout(); fig.savefig(FIG / "eda_estacionalidad.png", dpi=150)
plt.close(fig)

desc = panel["cantidad"].describe().round(2)
desc.to_csv(TAB / "eda_cantidad_describe.csv")
print(desc.to_string())
print("asimetria:", round(panel["cantidad"].skew(), 2))
