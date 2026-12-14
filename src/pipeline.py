"""Etapa 5 - Pipeline de preprocesamiento (un solo objeto, sin fuga de datos).

Numericas (rezagos): log1p -> imputar mediana (+indicador de faltante) -> estandarizar
Mes: transformador propio (seno y coseno) para que diciembre quede cerca de enero
Departamento: one-hot con categorias raras agrupadas
Distrito (1,814 categorias): TargetEncoder, que se ajusta SOLO con los datos de
entrenamiento porque va dentro del pipeline.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler, TargetEncoder)
from config import NUM_LAGS, SEMILLA


class MesCiclico(BaseEstimator, TransformerMixin):
    """Convierte el mes (1-12) en seno y coseno."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        m = np.asarray(X, dtype=float).reshape(-1)
        return np.c_[np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]

    def get_feature_names_out(self, names=None):
        return np.array(["mes_sin", "mes_cos"])


def crear_preprocesador(escalar=True):
    pasos = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
             ("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if escalar:
        pasos.append(("esc", StandardScaler()))
    return ColumnTransformer([
        ("lags", Pipeline(pasos), NUM_LAGS),
        ("anio", StandardScaler() if escalar else "passthrough", ["anio"]),
        ("mes", MesCiclico(), ["mes"]),
        ("dpto", OneHotEncoder(handle_unknown="infrequent_if_exist",
                               min_frequency=0.005, sparse_output=False), ["dpto"]),
        ("dist", TargetEncoder(target_type="continuous",
                               cv=KFold(5, shuffle=True, random_state=SEMILLA)),
         ["ubigeo"]),
    ])


def crear_modelo(algoritmo, **params):
    """Pipeline completo; el objetivo se modela en log1p y se devuelve en denuncias."""
    if algoritmo == "Ridge":
        reg, escalar = Ridge(**params), True
    else:
        reg, escalar = HistGradientBoostingRegressor(random_state=SEMILLA, **params), False
    pipe = Pipeline([("prep", crear_preprocesador(escalar)), ("reg", reg)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
