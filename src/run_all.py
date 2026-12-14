"""Ejecuta las etapas en orden; detiene la ejecución si alguna falla."""
from pathlib import Path
import subprocess
import sys
import time

CARPETA = Path(__file__).resolve().parent
ETAPAS = [
    "01_carga.py", "02_limpieza.py", "03_eda.py", "04_variables.py",
    "05_modelado.py", "06_validacion.py", "07_interpretacion.py", "08_departamentos.py",
    "09_pronostico.py",
]

if __name__ == "__main__":
    inicio = time.perf_counter()
    for etapa in ETAPAS:
        print(f"\n=== {etapa} ===", flush=True)
        subprocess.run([sys.executable, str(CARPETA / etapa)], check=True, cwd=CARPETA.parent)
    print(f"\nProceso completo: {time.perf_counter() - inicio:.1f} segundos.")
