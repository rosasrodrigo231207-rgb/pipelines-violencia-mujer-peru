"""Etapa 3: análisis exploratorio; años comparados en meses equivalentes."""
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
from config import PROC, FIG, TAB, DPTO_FOCO

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
panel = pd.read_csv(PROC / "panel_distrito_mes.csv", dtype={"ubigeo": str})
puno = panel[panel.dpto.eq(DPTO_FOCO)]
# %%
# Tabla de totales originales y comparación enero–último mes disponible para cada año
ultimo = int(panel.loc[panel.anio.eq(panel.anio.max()), "mes"].max())
def anual(df):
    return df.groupby("anio")["cantidad"].sum()
anual_total = pd.DataFrame({"peru": anual(panel), "puno": anual(puno)})
anual_total["meses_con_datos"] = panel.groupby("anio")["mes"].nunique()
anual_total["peru_periodo_comparable"] = anual(panel[panel.mes.le(ultimo)])
anual_total["puno_periodo_comparable"] = anual(puno[puno.mes.le(ultimo)])
anual_total.to_csv(TAB / "eda_denuncias_por_anio.csv")
print(anual_total.to_string())
# %%
# Años comparados en el mismo número de meses
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, c, titulo, color in zip(ax, ["peru_periodo_comparable", "puno_periodo_comparable"],
                               ["PERÚ", "PUNO"], ["#2A6F97", "#B45339"]):
    anual_total[c].plot.bar(ax=a, color=color, rot=45)
    a.set(title=titulo, xlabel="Año", ylabel="Denuncias registradas")
    a.grid(axis="y", alpha=.2)
fig.suptitle(f"Denuncias SIDPOL: comparación enero–mes {ultimo:02d} de cada año", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "eda_anual.png", dpi=160, bbox_inches="tight"); plt.close(fig)
# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(np.log1p(panel.cantidad), bins=35, color="#2A6F97")
ax.set(yscale="log", xlabel="log(1 + denuncias por distrito y mes)", ylabel="Frecuencia (escala log)",
       title="Distribución de los conteos registrados")
ax.text(.98, .95, f"Ceros: {100*panel.cantidad.eq(0).mean():.1f} %", transform=ax.transAxes, ha="right", va="top")
fig.tight_layout(); fig.savefig(FIG / "eda_distribucion.png", dpi=160); plt.close(fig)
# %%
# Patrón estacional de los totales mensuales, solamente años completos
completos = anual_total.index[anual_total.meses_con_datos.eq(12)]
tot = puno[puno.anio.isin(completos)].groupby(["anio", "mes"])["cantidad"].sum()
est = tot.groupby("mes").mean()
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(est.index, est.values, marker="o", color="#B45339")
ax.set(xticks=range(1, 13), xlabel="Mes", ylabel="Denuncias promedio por mes",
       title=f"Puno: estacionalidad (años completos {min(completos)}–{max(completos)})")
ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(FIG / "eda_estacionalidad.png", dpi=160); plt.close(fig)
panel["cantidad"].describe().round(2).to_csv(TAB / "eda_cantidad_describe.csv")
