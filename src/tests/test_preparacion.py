"""Pruebas unitarias de las funciones de preparación."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

from utils.preparacion import (  # noqa: E402
    cargar_datos_originales,
    cargar_particiones,
    cargar_particiones_desarrollo,
    crear_caracteristicas,
    preparar_particiones,
)


def datos_ejemplo(n=20):
    fechas = pd.date_range("2024-01-01", periods=n, freq="30s", tz="UTC")
    datos = pd.DataFrame({
        "createdAt": fechas,
        "ground_truth": [0, 1, 0, 2, 0] * (n // 5),
        "co2": range(n),
        "humidity": [40 + i for i in range(n)],
        "temperature_1": [20 + i / 10 for i in range(n)],
        "temperature_2": [21 + i / 10 for i in range(n)],
        "lux_1": [100 + i for i in range(n)],
        "lux_2": [110 + i for i in range(n)],
        "sound": [30 + i for i in range(n)],
        "server_cur_current": [1 + i / 100 for i in range(n)],
        "server_cur_power": [10 + i for i in range(n)],
        "pfsense_cur_current": [2 + i / 100 for i in range(n)],
        "pfsense_cur_power": [20 + i for i in range(n)],
        "socket_cur_current": [3 + i / 100 for i in range(n)],
        "socket_cur_power": [30 + i for i in range(n)],
    })
    return datos


class TestPreparacion(unittest.TestCase):
    def test_caracteristicas_temporales_y_sensoriales(self):
        resultado = crear_caracteristicas(datos_ejemplo())
        esperadas = {
            "hora_sin", "hora_cos", "dia_semana_sin", "dia_semana_cos",
            "co2_cambio", "co2_media_1min", "co2_desv_5min",
        }
        self.assertTrue(esperadas.issubset(resultado.columns))
        self.assertEqual(len(resultado), 20)
        self.assertTrue(resultado["createdAt"].is_monotonic_increasing)

    def test_caracteristicas_no_usan_observaciones_futuras(self):
        original = datos_ejemplo()
        modificado = original.copy()
        modificado.loc[10, "co2"] = 99999
        a = crear_caracteristicas(original)
        b = crear_caracteristicas(modificado)
        columnas = ["co2_cambio", "co2_media_1min", "co2_media_5min"]
        pd.testing.assert_series_equal(a.loc[:9, columnas[0]], b.loc[:9, columnas[0]])
        for columna in columnas[1:]:
            pd.testing.assert_series_equal(a.loc[:9, columna], b.loc[:9, columna])


    def test_ventana_temporal_respeta_timestamps_originales(self):
        # La lectura de t=00:00 no debe entrar en la ventana de un minuto
        # de t=00:06:30 solo por haber sido desplazada a la fila siguiente.
        fechas = pd.to_datetime([
            "2024-01-01T00:00:00Z",
            "2024-01-01T00:05:45Z",
            "2024-01-01T00:06:00Z",
            "2024-01-01T00:06:30Z",
        ])
        datos = pd.DataFrame({
            "createdAt": fechas,
            "ground_truth": [0, 0, 1, 0],
            "co2": [10.0, 20.0, 30.0, 40.0],
        })
        resultado = crear_caracteristicas(datos)
        # Para la fila de 00:06:30, la ventana previa de un minuto
        # contiene 20 y 30; la media correcta es 25.
        self.assertAlmostEqual(
            resultado.loc[3, "co2_media_1min"], 25.0
        )


    def test_ventana_no_reutiliza_lecturas_que_quedan_fuera_del_intervalo(self):
        fechas = pd.to_datetime([
            "2024-01-01T00:00:00Z",
            "2024-01-01T00:04:30Z",
            "2024-01-01T00:05:00Z",
            "2024-01-01T00:06:30Z",
        ])
        datos = pd.DataFrame({
            "createdAt": fechas,
            "ground_truth": [0, 0, 1, 0],
            "co2": [10.0, 20.0, 30.0, 40.0],
        })
        resultado = crear_caracteristicas(datos)
        # En t=00:06:30 la ventana [00:05:30, 00:06:30)
        # no contiene dos lecturas; no debe arrastrar la ventana de t=00:05.
        self.assertTrue(pd.isna(resultado.loc[3, "co2_media_1min"]))

    def test_caracteristicas_ordenan_con_empates_de_fecha_estables(self):
        original = datos_ejemplo(10)
        original.loc[4, "createdAt"] = original.loc[3, "createdAt"]
        desordenado = original.iloc[::-1].reset_index(drop=True)
        resultado = crear_caracteristicas(desordenado)
        self.assertTrue(resultado["createdAt"].is_monotonic_increasing)
        self.assertEqual(len(resultado), len(original))

    def test_particiones_temporales_y_objetivo_binario(self):
        X_train, X_val, X_test, y_train, y_val, y_test = preparar_particiones(
            datos_ejemplo(), proporciones=(0.6, 0.2, 0.2)
        )
        self.assertEqual((len(X_train), len(X_val), len(X_test)), (12, 4, 4))
        self.assertEqual((len(y_train), len(y_val), len(y_test)), (12, 4, 4))
        self.assertEqual(set(pd.concat([y_train, y_val, y_test]).unique()), {0, 1})
        self.assertEqual(list(X_train.columns), list(X_val.columns))
        self.assertEqual(list(X_val.columns), list(X_test.columns))
        self.assertNotIn("ground_truth", X_train.columns)
        self.assertNotIn("createdAt", X_train.columns)
        self.assertNotIn("socket_cur_current", X_train.columns)
        self.assertLess(X_train.index.max(), X_val.index.min())
        self.assertLess(X_val.index.max(), X_test.index.min())

    def test_etiquetas_siguen_al_registro_al_ordenar(self):
        datos = datos_ejemplo()
        desordenados = datos.iloc[::-1].reset_index(drop=True)
        X_train, X_val, X_test, y_train, y_val, y_test = preparar_particiones(
            desordenados, proporciones=(0.6, 0.2, 0.2)
        )
        esperado = (datos["ground_truth"] > 0).astype(int).reset_index(drop=True)
        observado = pd.concat([y_train, y_val, y_test]).reset_index(drop=True)
        pd.testing.assert_series_equal(observado, esperado, check_names=False)

    def test_rechaza_proporciones_invalidas(self):
        with self.assertRaises(ValueError):
            preparar_particiones(datos_ejemplo(), proporciones=(0.7, 0.2, 0.2))
        with self.assertRaises(ValueError):
            preparar_particiones(datos_ejemplo(), proporciones=(0.6, 0.4, 0.0))

    def test_rechaza_etiquetas_ausentes(self):
        datos = datos_ejemplo()
        datos.loc[3, "ground_truth"] = None
        with self.assertRaises(ValueError):
            preparar_particiones(datos)

    def test_carga_datos_ordena_fechas(self):
        datos = datos_ejemplo(5).iloc[::-1]
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "datos.csv"
            datos.to_csv(ruta, index=False)
            cargados = cargar_datos_originales(ruta)
        self.assertTrue(cargados["createdAt"].is_monotonic_increasing)


    def test_carga_desarrollo_no_requiere_ni_abre_test(self):
        datos = crear_caracteristicas(datos_ejemplo())
        datos["ocupado"] = (datos["ground_truth"] > 0).astype(int)
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            datos.iloc[:12].to_csv(ruta / "train.csv", index=False)
            datos.iloc[12:16].to_csv(ruta / "validation.csv", index=False)
            # No se crea test.csv: el cargador de desarrollo no debe necesitarlo.
            X_train, X_val, y_train, y_val = cargar_particiones_desarrollo(ruta)
        self.assertEqual((len(X_train), len(X_val)), (12, 4))
        self.assertEqual((len(y_train), len(y_val)), (12, 4))
        self.assertNotIn("ground_truth", X_train.columns)
        self.assertNotIn("createdAt", X_train.columns)

    def test_carga_particiones_mantiene_esquema(self):
        datos = crear_caracteristicas(datos_ejemplo())
        datos["ocupado"] = (datos["ground_truth"] > 0).astype(int)
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            datos.iloc[:12].to_csv(ruta / "train.csv", index=False)
            datos.iloc[12:16].to_csv(ruta / "validation.csv", index=False)
            datos.iloc[16:].to_csv(ruta / "test.csv", index=False)
            X_train, X_val, X_test, y_train, y_val, y_test = cargar_particiones(ruta)
        self.assertEqual((len(X_train), len(X_val), len(X_test)), (12, 4, 4))
        self.assertEqual(list(X_train.columns), list(X_val.columns))
        self.assertEqual(list(X_val.columns), list(X_test.columns))
        self.assertTrue(all(y.dtype.kind in "iu" for y in (y_train, y_val, y_test)))

    def test_undersampling_5_a_1_conserva_validacion_y_test(self):
        from utils.preparacion import (
            crear_undersampling_entrenamiento,
            cargar_particiones_desarrollo_undersampled,
        )

        datos = crear_caracteristicas(datos_ejemplo())
        datos["ocupado"] = 0
        datos.loc[[1, 6], "ocupado"] = 1
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            train = datos.iloc[:12].copy()
            validacion = datos.iloc[12:16].copy()
            test = datos.iloc[16:].copy()
            train.to_csv(ruta / "train.csv", index=False)
            validacion.to_csv(ruta / "validation.csv", index=False)
            test.to_csv(ruta / "test.csv", index=False)
            validacion_original = (ruta / "validation.csv").read_bytes()
            test_original = (ruta / "test.csv").read_bytes()

            resumen = crear_undersampling_entrenamiento(ruta, 5, 42)
            balanceado = pd.read_csv(resumen["ruta"])
            self.assertEqual(
                int(balanceado["ocupado"].eq(0).sum()),
                5 * int(balanceado["ocupado"].eq(1).sum()),
            )
            self.assertEqual(int(balanceado["ocupado"].sum()), int(train["ocupado"].sum()))
            self.assertEqual(list(balanceado.columns), list(train.columns))
            self.assertEqual((ruta / "validation.csv").read_bytes(), validacion_original)
            self.assertEqual((ruta / "test.csv").read_bytes(), test_original)

            X_train, X_val, y_train, y_val, _ = (
                cargar_particiones_desarrollo_undersampled(ruta, 5, 42)
            )
            self.assertEqual(len(X_train), len(balanceado))
            self.assertEqual(len(X_val), len(validacion))
            self.assertEqual(int(y_train.sum()), int(train["ocupado"].sum()))
            self.assertEqual(int(y_val.sum()), int(validacion["ocupado"].sum()))

    def test_undersampling_rechaza_proporcion_invalida(self):
        from utils.preparacion import crear_undersampling_entrenamiento
        datos = crear_caracteristicas(datos_ejemplo())
        datos["ocupado"] = (datos["ground_truth"] > 0).astype(int)
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            datos.to_csv(ruta / "train.csv", index=False)
            with self.assertRaises(ValueError):
                crear_undersampling_entrenamiento(ruta, 0)

    def test_carga_particiones_rechaza_esquema_distinto(self):
        datos = crear_caracteristicas(datos_ejemplo())
        datos["ocupado"] = (datos["ground_truth"] > 0).astype(int)
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta)
            datos.iloc[:12].to_csv(ruta / "train.csv", index=False)
            datos.iloc[12:16].drop(columns=["co2"]).to_csv(
                ruta / "validation.csv", index=False
            )
            datos.iloc[16:].to_csv(ruta / "test.csv", index=False)
            with self.assertRaises(ValueError):
                cargar_particiones(ruta)


if __name__ == "__main__":
    unittest.main()
