"""Pruebas pequeñas que documentan la ausencia de fuga y los casos límite."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import TargetEncoderTemporal, MesCiclico, crear_modelo
from variables import agregar_rezagos
from metricas import evaluar, wape
from config import COLS_X

class TestPipeline(unittest.TestCase):
    def test_encoder_no_usa_mes_actual_ni_futuro(self):
        X = pd.DataFrame({"ubigeo": ["a", "b", "a", "b", "a", "b"],
                          "anio": [2020]*6, "mes": [1,1,2,2,3,3]})
        y = np.array([1., 2., 3., 4., 5., 6.])
        original = TargetEncoderTemporal().fit_transform(X, y)
        otro = y.copy(); otro[2:] = 999
        mod = TargetEncoderTemporal().fit_transform(X, otro)
        np.testing.assert_allclose(original[:4], mod[:4])
        np.testing.assert_allclose(original[:2], 0)

    def test_encoder_desconocido(self):
        X = pd.DataFrame([["a",2020,1],["a",2020,2]])
        enc = TargetEncoderTemporal().fit(X, [2.,4.])
        self.assertEqual(enc.transform(pd.DataFrame([["b",2021,1]]))[0,0], 3.)

    def test_mes_ciclico(self):
        np.testing.assert_allclose(MesCiclico().fit_transform([[12]]), [[0,1]], atol=1e-10)

    def test_rezagos_no_utilizan_objetivo_actual(self):
        p = pd.DataFrame({"ubigeo": ["a"]*4, "periodo": [1,2,3,4], "cantidad": [1,2,3,99]})
        r = agregar_rezagos(p)
        self.assertEqual(r.lag1.iloc[-1], 3)
        self.assertEqual(r.media3.iloc[-1], 2)
        p.loc[3,"cantidad"] = 9999
        self.assertEqual(agregar_rezagos(p).media3.iloc[-1], 2)

    def test_rezagos_rechazan_mes_faltante(self):
        with self.assertRaises(ValueError):
            agregar_rezagos(pd.DataFrame({"ubigeo":["a","a"],"periodo":[1,3],"cantidad":[1,2]}))

    def test_metricas(self):
        self.assertEqual(evaluar([0,2], [-4,2])["MAE"], 0)
        self.assertTrue(np.isnan(wape([0,0], [1,2])))

    def test_modelo_desconocido(self):
        with self.assertRaises(ValueError):
            crear_modelo("nombre_invalido")

    def test_pipeline_predice_categoria_nueva(self):
        X = pd.DataFrame({"lag1":[1,2,3,4,5,6], "lag2":[np.nan,1,2,3,4,5],
                          "lag12":[1,np.nan,2,1,2,1], "media3":[1,np.nan,2,2,3,4],
                          "anio":[2020]*6,"mes":[1,2,3,4,5,6],
                          "dpto":["PUNO"]*6,"ubigeo":["210101"]*6})
        y=[1,3,2,4,6,5]
        modelo=crear_modelo("Ridge", alpha=1).fit(X[COLS_X], y)
        nuevo=X.iloc[-1:].assign(ubigeo="999999", dpto="NUEVO")
        pred=modelo.predict(nuevo[COLS_X])
        self.assertTrue(np.isfinite(pred).all() and (pred>=0).all())

if __name__ == "__main__":
    unittest.main()
