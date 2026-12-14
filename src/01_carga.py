"""Etapa 1: validación del esquema y unión de CSV originales de SIDPOL."""
# %%
from pathlib import Path
import sys
_AQUI = Path(__file__).resolve().parent if "__file__" in globals() else (Path.cwd() / "src" if (Path.cwd() / "src").is_dir() else Path.cwd())
sys.path.insert(0, str(_AQUI))
import pandas as pd
from config import RAW, INTERIM

ESQUEMA = ["AÑO_REGISTRO", "MES_REGISTRO", "UBIGEO_HECHO", "DPTO_HECHO", "PROV_HECHO", "DIST_HECHO", "CANTIDAD"]
NOMBRES = ["anio", "mes", "ubigeo", "dpto", "prov", "dist", "cantidad"]

def leer_csv(ruta):
    """Conserva el UBIGEO como texto; valida columnas y año del archivo."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(ruta, encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    if df.columns.tolist() != ESQUEMA:
        raise ValueError(f"{ruta.name}: esquema inesperado {df.columns.tolist()}")
    df.columns = NOMBRES
    anio_archivo = int(ruta.stem.rsplit("_", 1)[1])
    if df["anio"].isna().any() or not (df["anio"] == str(anio_archivo)).all():
        raise ValueError(f"{ruta.name}: año del contenido no coincide con el nombre")
    df["archivo"] = ruta.name
    return df

# %%
if __name__ == "__main__":
    archivos = sorted(RAW.glob("DATASET_Viol_Cont_Muj_*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No se hallaron archivos en {RAW}")
    anios = [int(a.stem.rsplit("_", 1)[1]) for a in archivos]
    if anios != list(range(min(anios), max(anios) + 1)):
        raise ValueError("Faltan archivos anuales en la secuencia")
    crudo = pd.concat([leer_csv(a) for a in archivos], ignore_index=True)
    print(crudo.groupby("archivo").size().to_string())
    print("Total filas originales:", len(crudo))
    crudo.to_csv(INTERIM / "denuncias_crudo.csv", index=False)
