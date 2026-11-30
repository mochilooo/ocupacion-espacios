# Ocupación de espacios

Proyecto de análisis de datos y aprendizaje automático para estudiar la ocupación de espacios a partir de mediciones de sensores ambientales y eléctricos.

## Objetivo

Explorar los datos, preparar las variables y probar modelos que permitan detectar si un espacio está ocupado. Las decisiones sobre el tipo de problema y los modelos se documentarán a medida que avance el análisis.

## Organización

- `datos/originales/`: archivos de datos originales. Se mantienen en local y no se suben al repositorio.
- `datos/procesados/`: datos transformados durante el análisis. Tampoco se suben al repositorio.
- `notebooks/`: análisis y experimentos en Jupyter.
- `modelos/`: modelos entrenados y otros archivos generados.
- `informes/`: resultados, gráficas y conclusiones.

## Preparación del entorno

Se recomienda crear un entorno virtual e instalar las dependencias:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

En Windows, la activación del entorno se realiza con:

```powershell
.venv\Scripts\Activate.ps1
```

## Datos

Copia el conjunto de datos original en `datos/originales/`. Esa carpeta está excluida de Git para evitar publicar los datos por error.

## Trabajo

El análisis se desarrollará paso a paso en los notebooks, dejando constancia de las decisiones tomadas y de los resultados obtenidos.
