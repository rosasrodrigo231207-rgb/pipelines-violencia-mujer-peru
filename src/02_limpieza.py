"""Etapa 2: limpieza, cobertura temporal y panel distrito-mes sin altas futuras.

El universo es el de UBIGEO observados en SIDPOL, NO un padrón oficial de
distritos. Se incorpora cada UBIGEO desde su primer registro. Esto evita
inventar ceros retrospectivos de un distrito todavía no observado.
"""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import pandas as pd
from config import INTERIM, PROC, TAB, DPTO_FOCO

CLAVE = ["ubigeo", "anio", "mes"]

def limpiar(crudo):
    crudo = crudo.copy()
    if crudo.isna().any().any():
        raise ValueError("Existen nulos en datos originales; revisarlos antes de asumir ceros.")
    for c in ["dpto", "prov", "dist"]:
        crudo[c] = crudo[c].str.strip().str.upper()
        if crudo[c].eq("").any():
            raise ValueError(f"Etiqueta geográfica vacía: {c}")
    for c in ["anio", "mes", "cantidad"]:
        valor = pd.to_numeric(crudo[c], errors="raise")
        if (valor % 1 != 0).any():
            raise ValueError(f"{c} contiene valores no enteros")
        crudo[c] = valor.astype(int)
    crudo["ubigeo"] = crudo["ubigeo"].str.strip().str.zfill(6)
    if not crudo["ubigeo"].str.fullmatch(r"\d{6}").all():
        raise ValueError("UBIGEO inválido")
    if not crudo["mes"].between(1, 12).all() or not crudo["cantidad"].ge(0).all():
        raise ValueError("Mes fuera de rango o cantidad negativa")
    if crudo.duplicated(CLAVE).any():
        raise ValueError("Clave distrito-mes duplicada; verificar origen antes de sumar.")
    crudo["periodo"] = crudo["anio"] * 12 + crudo["mes"]
    return crudo.sort_values(["periodo", "ubigeo"]).reset_index(drop=True)


def construir_panel(crudo):
    """Usa etiquetas de la primera observación, disponibles en ese momento."""
    inicio, fin = crudo["periodo"].min(), crudo["periodo"].max()
    if set(crudo["periodo"]) != set(range(inicio, fin + 1)):
        raise ValueError("Faltan meses completos; no se convierten en cero.")
    cat = (crudo.drop_duplicates("ubigeo", keep="first")
           [["ubigeo", "dpto", "prov", "dist", "periodo"]]
           .rename(columns={"periodo": "primer_periodo"}))
    meses = pd.DataFrame({"periodo": range(inicio, fin + 1)})
    meses["anio"] = (meses["periodo"] - 1) // 12
    meses["mes"] = (meses["periodo"] - 1) % 12 + 1
    panel = cat.merge(meses, how="cross").query("periodo >= primer_periodo").copy()
    panel = panel.merge(crudo[CLAVE + ["cantidad"]], on=CLAVE, how="left", validate="one_to_one")
    panel["registro_observado"] = panel["cantidad"].notna().astype(int)
    # Hipótesis documentada: si el mes existe nacionalmente y un distrito conocido
    # está ausente, el conteo registrado es cero. No equivale a violencia cero.
    panel["cantidad"] = panel["cantidad"].fillna(0).astype(int)
    panel["elegible_pronostico"] = (panel["periodo"] > panel["primer_periodo"]).astype(int)
    panel = panel.sort_values(["ubigeo", "periodo"]).reset_index(drop=True)
    if panel["cantidad"].sum() != crudo["cantidad"].sum():
        raise ValueError("No se conserva el total de denuncias")
    return panel, cat

# %%
if __name__ == "__main__":
    original = pd.read_csv(INTERIM / "denuncias_crudo.csv", dtype=str)
    crudo = limpiar(original)
    panel, cat = construir_panel(crudo)
    nombres = crudo.groupby("ubigeo")[["dpto", "prov", "dist"]].nunique()
    conflictos = nombres[(nombres > 1).any(axis=1)].index
    crudo.loc[crudo["ubigeo"].isin(conflictos), ["ubigeo", "dpto", "prov", "dist"]].drop_duplicates().to_csv(
        TAB / "conflictos_geograficos.csv", index=False)
    print("Conflictos de etiquetas:", len(conflictos))
    resumen = {
        "filas_crudo": len(crudo),
        "nulos_total": int(original.isna().sum().sum()),
        "duplicados_anio_mes_ubigeo": int(crudo.duplicated(CLAVE).sum()),
        "distritos_observados": len(cat),
        "filas_panel": len(panel),
        "distritos_mes_registrados": int(panel["registro_observado"].sum()),
        "filas_elegibles_pronostico": int(panel["elegible_pronostico"].sum()),
        "pct_ceros_panel": round(100 * panel["cantidad"].eq(0).mean(), 2),
        "pct_ceros_panel_puno": round(100 * panel.loc[panel.dpto.eq(DPTO_FOCO), "cantidad"].eq(0).mean(), 2),
        "distritos_puno_observados": int(cat.dpto.eq(DPTO_FOCO).sum()),
        "denuncias_totales": int(panel["cantidad"].sum()),
        "conflictos_ubigeo": len(conflictos),
    }
    panel.to_csv(PROC / "panel_distrito_mes.csv", index=False)
    pd.Series(resumen, name="valor").to_csv(TAB / "limpieza_resumen.csv")
    print(pd.Series(resumen).to_string())
