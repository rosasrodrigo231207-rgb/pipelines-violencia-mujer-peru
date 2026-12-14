"""Etapa 1 - Carga: lee los 9 CSV anuales (2018-2026) y los une en uno solo."""

import sys
from pathlib import Path
try:                                        # ejecutando el archivo completo
    _AQUI = Path(__file__).resolve().parent
except NameError:                           # Positron: ejecutando por celdas
    _AQUI = Path.cwd() / "src" if (Path.cwd() / "src").exists() else Path.cwd()
sys.path.insert(0, str(_AQUI))

# %%

import pandas as pd
from config import RAW, INTERIM

NOMBRES = ["anio", "mes", "ubigeo", "dpto", "prov", "dist", "cantidad"]


def leer_csv(ruta):
    """Los archivos del MININTER vienen en latin-1 y separados por coma."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(ruta, encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    assert df.shape[1] == 7, f"{ruta.name}: se esperaban 7 columnas"
    df.columns = NOMBRES  # el orden es AÑO, MES, UBIGEO, DPTO, PROV, DIST, CANTIDAD
    df["archivo"] = ruta.name
    return df


if __name__ == "__main__":
    archivos = sorted(RAW.glob("DATASET_Viol_Cont_Muj_*.csv"))
    crudo = pd.concat([leer_csv(a) for a in archivos], ignore_index=True)
    print(crudo.groupby("archivo").size().to_string())
    print("Total de filas:", len(crudo))
    crudo.to_csv(INTERIM / "denuncias_crudo.csv", index=False)
