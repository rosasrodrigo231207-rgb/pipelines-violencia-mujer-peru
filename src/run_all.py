"""Ejecuta todo el proyecto en orden: python src/run_all.py"""
import subprocess, sys
from pathlib import Path

carpeta = Path(__file__).parent
for script in ["01_carga.py", "02_limpieza.py", "03_eda.py", "04_variables.py",
               "05_modelado.py", "06_validacion.py", "07_interpretacion.py", "08_departamentos.py"]:
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, str(carpeta / script)], check=True, cwd=carpeta)
