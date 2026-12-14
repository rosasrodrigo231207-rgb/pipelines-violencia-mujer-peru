"""Métricas en escala original (denuncias), con predicción no negativa."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer

def evaluar(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    return {"MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred)) if len(y) > 1 else float("nan"),
            "WAPE_%": wape(y, pred)}

def wape(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.clip(np.asarray(pred, dtype=float), 0, None)
    return float(100 * np.abs(y - pred).sum() / y.sum()) if y.sum() > 0 else float("nan")

def mae_no_negativo(y, pred):
    return float(mean_absolute_error(y, np.maximum(pred, 0)))

SCORER_MAE = make_scorer(mae_no_negativo, greater_is_better=False)
