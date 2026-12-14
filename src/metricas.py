"""Metricas en la escala original (denuncias por distrito y mes)."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluar(y, pred):
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": r2_score(y, pred)}
