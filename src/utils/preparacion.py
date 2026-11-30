"""Funciones comunes para preparar los datos del proyecto.

Los CSV generados se guardan localmente en src/data y están excluidos de Git.
"""
from pathlib import Path
import numpy as np
import pandas as pd

COLUMNAS_EXCLUIR = {"createdAt", "ground_truth", "ocupado", "socket_cur_current"}

def cargar_datos_originales(ruta=None):
    """Carga el CSV original sin modificarlo."""
    if ruta is None:
        ruta = Path(__file__).resolve().parents[1] / "data" / "originales" / "final_dataset_csv.csv"
    datos = pd.read_csv(ruta)
    datos["createdAt"] = pd.to_datetime(datos["createdAt"], utc=True, errors="raise")
    return datos.sort_values("createdAt").reset_index(drop=True)

def crear_caracteristicas(datos):
    """Crea variables temporales y estadísticas usando solo el pasado."""
    resultado = datos.copy()
    fecha_local = resultado["createdAt"].dt.tz_convert("America/Sao_Paulo")
    minuto = fecha_local.dt.hour * 60 + fecha_local.dt.minute
    dia = fecha_local.dt.dayofweek
    resultado["hora_sin"] = np.sin(2 * np.pi * minuto / 1440)
    resultado["hora_cos"] = np.cos(2 * np.pi * minuto / 1440)
    resultado["dia_semana_sin"] = np.sin(2 * np.pi * dia / 7)
    resultado["dia_semana_cos"] = np.cos(2 * np.pi * dia / 7)

    sensores_cambio = [
        "co2", "humidity", "temperature_1", "temperature_2",
        "lux_1", "lux_2", "sound", "server_cur_current",
        "server_cur_power", "pfsense_cur_current",
        "pfsense_cur_power", "socket_cur_power"
    ]
    for variable in sensores_cambio:
        if variable in resultado:
            resultado[f"{variable}_cambio"] = resultado[variable].diff()

    indice = resultado.set_index("createdAt")
    sensores_ventana = [
        "co2", "humidity", "temperature_1", "lux_1",
        "sound", "socket_cur_power"
    ]
    for variable in sensores_ventana:
        if variable not in indice:
            continue
        pasado = indice[variable].shift(1)
        for ventana in ("1min", "5min"):
            indice[f"{variable}_media_{ventana}"] = pasado.rolling(
                ventana, min_periods=2
            ).mean()
            indice[f"{variable}_desv_{ventana}"] = pasado.rolling(
                ventana, min_periods=2
            ).std()
    return indice.reset_index()

def preparar_particiones(datos=None, proporciones=(0.60, 0.20, 0.20)):
    """Devuelve X/y de entrenamiento, validación y prueba en orden temporal."""
    if datos is None:
        datos = cargar_datos_originales()
    if not np.isclose(sum(proporciones), 1.0):
        raise ValueError("Las proporciones deben sumar 1.")
    datos = crear_caracteristicas(datos)
    datos["ocupado"] = (datos["ground_truth"] > 0).astype(int)

    n = len(datos)
    c1 = int(n * proporciones[0])
    c2 = int(n * (proporciones[0] + proporciones[1]))
    bloques = (datos.iloc[:c1], datos.iloc[c1:c2], datos.iloc[c2:])
    columnas = [
        c for c in datos.columns
        if c not in COLUMNAS_EXCLUIR
    ]
    X_train, X_val, X_test = (
        bloque[columnas].copy() for bloque in bloques
    )
    y_train, y_val, y_test = (
        bloque["ocupado"].copy() for bloque in bloques
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def guardar_particiones(carpeta=None):
    """Genera train.csv, validation.csv y test.csv en src/data."""
    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    datos = crear_caracteristicas(cargar_datos_originales())
    datos["ocupado"] = (datos["ground_truth"] > 0).astype(int)
    n = len(datos)
    c1, c2 = int(n * 0.60), int(n * 0.80)
    for nombre, bloque in (
        ("train.csv", datos.iloc[:c1]),
        ("validation.csv", datos.iloc[c1:c2]),
        ("test.csv", datos.iloc[c2:])
    ):
        bloque.to_csv(carpeta / nombre, index=False)
    return {
        "train": (c1, int(datos.iloc[:c1]["ocupado"].sum())),
        "validation": (c2-c1, int(datos.iloc[c1:c2]["ocupado"].sum())),
        "test": (n-c2, int(datos.iloc[c2:]["ocupado"].sum()))
    }

def cargar_particiones(carpeta=None):
    """Carga los tres CSV locales y devuelve X/y con el mismo esquema."""
    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    carpeta = Path(carpeta)
    bloques = [
        pd.read_csv(carpeta / nombre)
        for nombre in ("train.csv", "validation.csv", "test.csv")
    ]
    objetivo = "ocupado"
    excluir = COLUMNAS_EXCLUIR | {objetivo}
    columnas = [c for c in bloques[0].columns if c not in excluir]
    X_train, X_val, X_test = (b[columnas].copy() for b in bloques)
    y_train, y_val, y_test = (b[objetivo].astype(int) for b in bloques)
    return X_train, X_val, X_test, y_train, y_val, y_test
