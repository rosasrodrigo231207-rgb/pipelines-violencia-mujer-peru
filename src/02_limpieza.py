"""Etapa 2 - Limpieza: tipos, codigos UBIGEO, duplicados y panel distrito-mes."""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import pandas as pd
from config import INTERIM, PROC, TAB, DPTO_FOCO

crudo = pd.read_csv(INTERIM / "denuncias_crudo.csv", dtype=str)
resumen = {}

# %%
# 1) tipos y texto
for c in ("dpto", "prov", "dist"):
    crudo[c] = crudo[c].str.strip().str.upper()
crudo["anio"] = crudo["anio"].astype(int)
crudo["mes"] = crudo["mes"].astype(int)
crudo["cantidad"] = crudo["cantidad"].astype(int)
# el UBIGEO pierde el cero inicial al leerse como numero (p. ej. 21806 -> 021806)
crudo["ubigeo"] = crudo["ubigeo"].str.strip().str.zfill(6)
resumen["filas_crudo"] = len(crudo)
resumen["nulos_total"] = int(crudo.isna().sum().sum())
resumen["mes_fuera_1_12"] = int((~crudo["mes"].between(1, 12)).sum())
resumen["cantidad_menor_1"] = int((crudo["cantidad"] < 1).sum())
resumen["texto_con_caracteres_raros"] = int(crudo["dist"].str.contains("Ã|�").sum())

# %%
# 2) duplicados por (anio, mes, ubigeo): se suman
dup = crudo.duplicated(["anio", "mes", "ubigeo"]).sum()
resumen["duplicados_anio_mes_ubigeo"] = int(dup)
base = (crudo.groupby(["anio", "mes", "ubigeo"], as_index=False)
        .agg(dpto=("dpto", "first"), prov=("prov", "first"),
             dist=("dist", "first"), cantidad=("cantidad", "sum")))

# %%
# 3) catalogo de distritos (un nombre por UBIGEO: el mas frecuente)
cat = (crudo.groupby("ubigeo")[["dpto", "prov", "dist"]]
       .agg(lambda s: s.mode().iat[0]).reset_index())
resumen["distritos"] = len(cat)
resumen["ubigeo_con_mas_de_un_nombre"] = int(
    (crudo.groupby("ubigeo")["dist"].nunique() > 1).sum())

# %%
# 4) panel completo distrito x mes: si un distrito-mes no aparece, no hubo denuncias
ult = base[["anio", "mes"]].drop_duplicates().sort_values(["anio", "mes"])
meses = ult.assign(periodo=ult["anio"] * 12 + ult["mes"])
panel = cat.merge(meses, how="cross")
panel = panel.merge(base[["anio", "mes", "ubigeo", "cantidad"]],
                    on=["anio", "mes", "ubigeo"], how="left")
resumen["distrito_mes_con_denuncias"] = int(panel["cantidad"].notna().sum())
panel["cantidad"] = panel["cantidad"].fillna(0).astype(int)
panel = panel.sort_values(["ubigeo", "periodo"]).reset_index(drop=True)
resumen["filas_panel"] = len(panel)
resumen["pct_ceros_panel"] = round(100 * (panel["cantidad"] == 0).mean(), 1)
resumen["pct_ceros_panel_puno"] = round(
    100 * (panel.loc[panel["dpto"] == DPTO_FOCO, "cantidad"] == 0).mean(), 1)
resumen["distritos_puno"] = int((cat["dpto"] == DPTO_FOCO).sum())
resumen["primer_periodo"] = f'{int(ult.iloc[0].anio)}-{int(ult.iloc[0].mes):02d}'
resumen["ultimo_periodo"] = f'{int(ult.iloc[-1].anio)}-{int(ult.iloc[-1].mes):02d}'

panel.to_csv(PROC / "panel_distrito_mes.csv", index=False)
pd.Series(resumen, name="valor").to_csv(TAB / "limpieza_resumen.csv")
print(pd.Series(resumen).to_string())
