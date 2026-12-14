"""Funciones reutilizables para variables de pronóstico de un mes."""
import pandas as pd


def agregar_rezagos(panel):
    panel = panel.sort_values(["ubigeo", "periodo"]).reset_index(drop=True).copy()
    if panel.duplicated(["ubigeo", "periodo"]).any():
        raise ValueError("Duplicados distrito-periodo")
    saltos = panel.groupby("ubigeo")["periodo"].diff().dropna()
    if not saltos.eq(1).all():
        raise ValueError("Los rezagos requieren meses consecutivos por UBIGEO")
    grupo = panel.groupby("ubigeo")["cantidad"]
    for n in (1, 2, 12):
        panel[f"lag{n}"] = grupo.shift(n)
    panel["media3"] = grupo.transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    return panel
