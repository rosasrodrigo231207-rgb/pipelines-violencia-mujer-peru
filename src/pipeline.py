"""Preprocesamiento con Pipeline + ColumnTransformer y codificación temporal.

En el escenario correcto, el ajuste se limita al entrenamiento. El encoder
supervisado calcula las representaciones de entrenamiento con meses anteriores,
y congela lo aprendido al predecir el bloque de validación/prueba.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted
from config import NUM_LAGS, SEMILLA


class MesCiclico(TransformerMixin, BaseEstimator):
    """Transformación seno/coseno: diciembre y enero quedan próximos."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        m = np.asarray(X, dtype=float).reshape(-1)
        if not np.isfinite(m).all() or not ((1 <= m) & (m <= 12)).all():
            raise ValueError("Mes fuera de 1–12")
        return np.c_[np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]

    def get_feature_names_out(self, input_features=None):
        return np.array(["mes_sin", "mes_cos"])


class TargetEncoderTemporal(TransformerMixin, BaseEstimator):
    """Media suavizada del objetivo histórico por UBIGEO.

    fit_transform: cada bloque mensual excluye su propio mes y todos los meses
    posteriores. fit: aprende el mapa completo del conjunto recibido. transform:
    aplica ese mapa fijo; un UBIGEO no visto recibe la media global de train.
    No requiere pasar fechas futuras ni el objetivo durante inferencia.
    """
    def __init__(self, suavizado=12.0):
        self.suavizado = suavizado

    @staticmethod
    def _datos(X, y=None):
        arr = np.asarray(X)
        d = pd.DataFrame({
            "ubigeo": arr[:, 0].astype(str),
            "periodo": arr[:, 1].astype(int) * 12 + arr[:, 2].astype(int),
        })
        if y is not None:
            d["y"] = np.asarray(y, dtype=float).reshape(-1)
        return d

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("El encoder necesita y durante fit")
        if self.suavizado <= 0:
            raise ValueError("suavizado debe ser positivo")
        d = self._datos(X, y)
        self.media_global_ = float(d.y.mean())
        agg = d.groupby("ubigeo").y.agg(["sum", "count"])
        self.mapa_ = ((agg["sum"] + self.suavizado * self.media_global_) /
                      (agg["count"] + self.suavizado)).to_dict()
        self.ultimo_periodo_ = int(d.periodo.max())
        return self

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        d = self._datos(X, y)
        # Acumulados mensuales: restar el mes actual excluye todo el bloque.
        por_mes = d.groupby("periodo", sort=True).y.agg(["sum", "count"])
        previo_global = (por_mes.cumsum() - por_mes)
        prior = (previo_global["sum"] / previo_global["count"].replace(0, np.nan)).fillna(0.0)
        por_dist = d.groupby(["ubigeo", "periodo"], sort=True).y.agg(["sum", "count"])
        previo_dist = por_dist.groupby(level=0).cumsum() - por_dist
        enc = d.join(previo_dist.rename(columns={"sum": "suma", "count": "n"}),
                     on=["ubigeo", "periodo"])
        prior_fila = enc.periodo.map(prior)
        valores = (enc.suma + self.suavizado * prior_fila) / (enc.n + self.suavizado)
        return valores.to_numpy().reshape(-1, 1)

    def transform(self, X):
        check_is_fitted(self, ["mapa_", "media_global_"])
        d = self._datos(X)
        return d.ubigeo.map(self.mapa_).fillna(self.media_global_).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["ubigeo_media_historica"])


def crear_preprocesador():
    """Mismos transformadores para todos los escenarios y algoritmos."""
    numericas = Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("imputacion", SimpleImputer(strategy="median", add_indicator=True)),
        ("escala", StandardScaler()),
    ])
    return ColumnTransformer([
        ("rezagos", numericas, NUM_LAGS),
        ("anio", StandardScaler(), ["anio"]),
        ("mes", MesCiclico(), ["mes"]),
        ("departamento", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["dpto"]),
        ("distrito", TargetEncoderTemporal(), ["ubigeo", "anio", "mes"]),
    ])


def crear_regresor(algoritmo, **params):
    if algoritmo == "Ridge":
        return Ridge(**params)
    if algoritmo == "HistGradientBoosting":
        # Evita la partición aleatoria interna de early stopping.
        return HistGradientBoostingRegressor(random_state=SEMILLA, early_stopping=False, **params)
    raise ValueError(f"Algoritmo desconocido: {algoritmo}")


def inversa_no_negativa(z):
    return np.maximum(np.expm1(z), 0.0)


def crear_modelo(algoritmo, **params):
    pipe = Pipeline([("prep", crear_preprocesador()), ("reg", crear_regresor(algoritmo, **params))])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=inversa_no_negativa)
