"""Funciones comunes para preparar los datos del proyecto.

Las particiones y los modelos generados se guardan localmente y están excluidos de Git.
Las características temporales se calculan cronológicamente y solo utilizan el pasado.
"""
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNAS_EXCLUIR = {"createdAt", "ground_truth", "ocupado", "socket_cur_current"}
PROPORCIONES_PARTICION = (0.60, 0.20, 0.20)


def cargar_datos_originales(ruta=None):
    """Carga el CSV original, convierte la fecha a UTC y ordena de forma estable."""
    if ruta is None:
        ruta = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "originales"
            / "final_dataset_csv.csv"
        )

    datos = pd.read_csv(ruta)
    if "createdAt" not in datos.columns:
        raise ValueError("El CSV debe contener la columna 'createdAt'.")

    datos["createdAt"] = pd.to_datetime(
        datos["createdAt"], utc=True, errors="raise"
    )
    return (
        datos.sort_values("createdAt", kind="mergesort")
        .reset_index(drop=True)
    )


def crear_caracteristicas(datos):
    """Crea variables temporales y estadísticas móviles usando solo observaciones anteriores.

    Se ordena cronológicamente de forma estable. Las ventanas usan intervalos
    [t - ventana, t), excluyen la observación actual y respetan timestamps
    irregulares. Se calculan antes de dividir para conservar el contexto histórico
    anterior a cada partición, sin utilizar observaciones ni etiquetas futuras.
    """
    requeridas = {"createdAt"}
    faltantes = requeridas.difference(datos.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas necesarias: {sorted(faltantes)}")

    resultado = datos.copy()
    resultado["createdAt"] = pd.to_datetime(
        resultado["createdAt"], utc=True, errors="raise"
    )
    resultado = (
        resultado.sort_values("createdAt", kind="mergesort")
        .reset_index(drop=True)
    )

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
        if variable in resultado.columns:
            resultado[f"{variable}_cambio"] = resultado[variable].diff()

    indice = resultado.set_index("createdAt")
    sensores_ventana = [
        "co2", "humidity", "temperature_1", "lux_1",
        "sound", "socket_cur_power"
    ]
    for variable in sensores_ventana:
        if variable not in indice.columns:
            continue
        for ventana in ("1min", "5min"):
            # closed="left" excluye la observación actual e incluye solo
            # lecturas con timestamp en [t - ventana, t). Es causal y respeta
            # el tiempo real incluso cuando los intervalos son irregulares.
            indice[f"{variable}_media_{ventana}"] = indice[variable].rolling(
                ventana, min_periods=2, closed="left"
            ).mean()
            indice[f"{variable}_desv_{ventana}"] = indice[variable].rolling(
                ventana, min_periods=2, closed="left"
            ).std()

    return indice.reset_index()


def _validar_objetivo(datos):
    """Comprueba que la etiqueta original se puede convertir en ocupación binaria."""
    if "ground_truth" not in datos.columns:
        raise ValueError("El dataset debe contener la columna 'ground_truth'.")
    objetivo = pd.to_numeric(datos["ground_truth"], errors="raise")
    if objetivo.isna().any():
        raise ValueError("La columna 'ground_truth' contiene valores ausentes.")
    if not np.isfinite(objetivo.to_numpy(dtype=float)).all():
        raise ValueError("La columna 'ground_truth' contiene valores no finitos.")
    if (objetivo < 0).any():
        raise ValueError("La columna 'ground_truth' no puede contener valores negativos.")
    return objetivo


def preparar_particiones(datos=None, proporciones=PROPORCIONES_PARTICION):
    """Devuelve X/y de entrenamiento, validación y prueba en orden temporal."""
    if datos is None:
        datos = cargar_datos_originales()

    if len(proporciones) != 3:
        raise ValueError("Se necesitan tres proporciones: train, validación y test.")
    if any((not np.isfinite(p) or p <= 0) for p in proporciones):
        raise ValueError("Todas las proporciones deben ser positivas y finitas.")
    if not np.isclose(sum(proporciones), 1.0):
        raise ValueError("Las proporciones deben sumar 1.")

    datos = datos.copy()
    objetivo = _validar_objetivo(datos)
    datos["ocupado"] = (objetivo.to_numpy() > 0).astype(int)
    # La etiqueta se ordena junto con su observación durante el feature engineering.
    datos = crear_caracteristicas(datos)

    n = len(datos)
    c1 = int(n * proporciones[0])
    c2 = int(n * (proporciones[0] + proporciones[1]))
    bloques = (datos.iloc[:c1], datos.iloc[c1:c2], datos.iloc[c2:])

    columnas = [c for c in datos.columns if c not in COLUMNAS_EXCLUIR]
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

    datos = cargar_datos_originales()
    objetivo = _validar_objetivo(datos)
    datos["ocupado"] = (objetivo.to_numpy() > 0).astype(int)
    datos = crear_caracteristicas(datos)

    n = len(datos)
    c1 = int(n * PROPORCIONES_PARTICION[0])
    c2 = int(n * (PROPORCIONES_PARTICION[0] + PROPORCIONES_PARTICION[1]))
    bloques = {
        "train.csv": datos.iloc[:c1],
        "validation.csv": datos.iloc[c1:c2],
        "test.csv": datos.iloc[c2:],
    }

    for nombre, bloque in bloques.items():
        bloque.to_csv(carpeta / nombre, index=False)

    return {
        "train": (len(bloques["train.csv"]), int(bloques["train.csv"]["ocupado"].sum())),
        "validation": (
            len(bloques["validation.csv"]),
            int(bloques["validation.csv"]["ocupado"].sum()),
        ),
        "test": (len(bloques["test.csv"]), int(bloques["test.csv"]["ocupado"].sum())),
    }



def cargar_particiones_desarrollo(carpeta=None):
    """Carga solo entrenamiento y validación; no abre el CSV de prueba.

    Esta función se utiliza durante la selección y experimentación para reducir
    el riesgo de consultar accidentalmente el holdout histórico.
    """
    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    carpeta = Path(carpeta)
    rutas = [carpeta / "train.csv", carpeta / "validation.csv"]
    faltantes = [str(ruta) for ruta in rutas if not ruta.exists()]
    if faltantes:
        raise FileNotFoundError(
            "No se encuentran las particiones de desarrollo: " + ", ".join(faltantes)
        )

    train, validacion = [pd.read_csv(ruta) for ruta in rutas]
    if list(train.columns) != list(validacion.columns):
        raise ValueError(
            "validation.csv no tiene las mismas columnas y el mismo orden que train.csv."
        )
    if "ocupado" not in train.columns:
        raise ValueError("Las particiones deben contener la variable objetivo 'ocupado'.")
    for nombre, bloque in (("train.csv", train), ("validation.csv", validacion)):
        if bloque["ocupado"].isna().any():
            raise ValueError(f"{nombre} contiene etiquetas ausentes.")
        if not set(bloque["ocupado"].unique()).issubset({0, 1}):
            raise ValueError(f"{nombre} debe contener únicamente etiquetas 0 y 1.")

    excluir = COLUMNAS_EXCLUIR | {"ocupado"}
    columnas = [c for c in train.columns if c not in excluir]
    X_train, X_val = train[columnas].copy(), validacion[columnas].copy()
    y_train, y_val = train["ocupado"].astype(int), validacion["ocupado"].astype(int)
    return X_train, X_val, y_train, y_val


def cargar_particiones(carpeta=None):
    """Carga las tres particiones y comprueba que mantienen el mismo esquema."""
    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    carpeta = Path(carpeta)

    nombres = ("train.csv", "validation.csv", "test.csv")
    rutas = [carpeta / nombre for nombre in nombres]
    faltantes = [str(ruta) for ruta in rutas if not ruta.exists()]
    if faltantes:
        raise FileNotFoundError(
            "No se encuentran las particiones necesarias: " + ", ".join(faltantes)
        )

    bloques = [pd.read_csv(ruta) for ruta in rutas]
    columnas_base = list(bloques[0].columns)
    for nombre, bloque in zip(nombres[1:], bloques[1:]):
        if list(bloque.columns) != columnas_base:
            raise ValueError(
                f"{nombre} no tiene las mismas columnas y el mismo orden que {nombres[0]}."
            )

    if "ocupado" not in columnas_base:
        raise ValueError("Las particiones deben contener la columna objetivo 'ocupado'.")
    if any(bloque["ocupado"].isna().any() for bloque in bloques):
        raise ValueError("La variable 'ocupado' contiene valores ausentes.")
    if any(not set(bloque["ocupado"].unique()).issubset({0, 1}) for bloque in bloques):
        raise ValueError("La variable 'ocupado' debe contener únicamente 0 y 1.")

    excluir = COLUMNAS_EXCLUIR | {"ocupado"}
    columnas = [c for c in columnas_base if c not in excluir]
    X_train, X_val, X_test = (
        bloque[columnas].copy() for bloque in bloques
    )
    y_train, y_val, y_test = (
        bloque["ocupado"].astype(int) for bloque in bloques
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def crear_undersampling_entrenamiento(carpeta=None, proporcion_vacios_por_ocupado=5, random_state=42):
    """Guarda una copia del entrenamiento con una proporción controlada de clases."""
    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    carpeta = Path(carpeta)
    if not isinstance(proporcion_vacios_por_ocupado, (int, np.integer)) or proporcion_vacios_por_ocupado < 1:
        raise ValueError("La proporción debe ser un entero positivo.")
    ruta_train = carpeta / "train.csv"
    if not ruta_train.exists():
        raise FileNotFoundError(f"No se encuentra el entrenamiento: {ruta_train}")
    train = pd.read_csv(ruta_train)
    if "ocupado" not in train.columns:
        raise ValueError("train.csv debe contener la columna 'ocupado'.")
    if train["ocupado"].isna().any() or not set(train["ocupado"].unique()).issubset({0, 1}):
        raise ValueError("La columna 'ocupado' debe contener únicamente 0 y 1 sin ausentes.")
    ocupados = train.loc[train["ocupado"].eq(1)]
    vacios = train.loc[train["ocupado"].eq(0)]
    if ocupados.empty:
        raise ValueError("No hay registros ocupados en train.csv.")
    n_vacios = min(len(vacios), proporcion_vacios_por_ocupado * len(ocupados))
    vacios_muestreados = vacios.sample(n=n_vacios, random_state=random_state, replace=False)
    indices = sorted(ocupados.index.tolist() + vacios_muestreados.index.tolist())
    balanceado = train.loc[indices].reset_index(drop=True)
    salida = carpeta / "procesados"
    salida.mkdir(parents=True, exist_ok=True)
    ruta_salida = salida / f"train_undersampling_{proporcion_vacios_por_ocupado}_1.csv"
    balanceado.to_csv(ruta_salida, index=False)
    return {
        "ruta": ruta_salida,
        "registros_originales": len(train),
        "vacios_originales": len(vacios),
        "ocupados_originales": len(ocupados),
        "registros_balanceados": len(balanceado),
        "vacios_balanceados": int(balanceado["ocupado"].eq(0).sum()),
        "ocupados_balanceados": int(balanceado["ocupado"].eq(1).sum()),
        "proporcion": proporcion_vacios_por_ocupado,
        "random_state": random_state,
    }


def cargar_particiones_desarrollo_undersampled(carpeta=None, proporcion_vacios_por_ocupado=5, random_state=42):
    """Carga el entrenamiento remuestreado y la validación original."""
    if carpeta is None:
        carpeta = Path(__file__).resolve().parents[1] / "data"
    carpeta = Path(carpeta)
    X_train, X_val, y_train, y_val = cargar_particiones_desarrollo(carpeta)
    resumen = crear_undersampling_entrenamiento(carpeta, proporcion_vacios_por_ocupado, random_state)
    train_balanceado = pd.read_csv(resumen["ruta"])
    excluir = COLUMNAS_EXCLUIR | {"ocupado"}
    columnas = [c for c in train_balanceado.columns if c not in excluir]
    if columnas != list(X_train.columns):
        raise ValueError("El entrenamiento balanceado no conserva el esquema original.")
    return (
        train_balanceado[columnas].copy(),
        X_val,
        train_balanceado["ocupado"].astype(int),
        y_val,
        resumen,
    )
