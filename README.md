# Ocupación de espacios

Proyecto de análisis de datos y aprendizaje automático para estudiar la ocupación de espacios a partir de mediciones de sensores ambientales y eléctricos.

## Objetivo

Explorar los datos, preparar las variables y probar modelos que permitan detectar si un espacio está ocupado. Las decisiones sobre el tipo de problema y los modelos se documentan en los notebooks.

## Organización

- `datos/originales/`: archivos de datos originales. Se mantienen en local y no se suben al repositorio.
- `datos/procesados/`: datos transformados durante el análisis. Tampoco se suben al repositorio.
- `notebooks/`: análisis y experimentos en Jupyter.
- `modelos/`: modelos entrenados y otros archivos generados.
- `informes/`: resultados, gráficas y conclusiones.

## Recorrido del análisis

Los notebooks están numerados para seguir el desarrollo del proyecto:

1. Carga y revisión inicial de datos.
2. Definición del problema de aprendizaje automático.
3. Separación cronológica de entrenamiento y prueba.
4. Análisis de la variable objetivo.
5. Comprensión de las variables.
6. Reducción preliminar de variables.
7. Análisis univariante.
8. Análisis bivariante.
9. Eliminación preliminar de variables redundantes.
10. Detección de duplicados.
11. Análisis de valores ausentes.
12. Detección de anomalías y errores.
13. Análisis de valores atípicos.
14. Ingeniería de características.
15. Selección exploratoria de características.
16. Definición de métricas de evaluación.
17. Comparación inicial de modelos.
18. Ajuste de hiperparámetros con validación temporal.
19. Pipelines y selección del umbral.
20. Evaluación final y conclusiones.

Los apartados 17 a 20 utilizan una división cronológica común: 60 % para entrenamiento, 20 % para validación y 20 % para prueba final. La prueba se reserva hasta el último apartado. No se debe utilizar para elegir variables, modelos ni umbrales.

## Preparación del entorno

Instala las dependencias desde la raíz del proyecto:

```bash
pip install -r requirements.txt
```

## Datos

Copia el conjunto de datos original en `datos/originales/` con el nombre `final_dataset_csv.csv`. Esa carpeta está excluida de Git para evitar publicar los datos por error.

## Consideraciones

- El objetivo se ha planteado como clasificación binaria: vacío (0) y ocupado (1 o más).
- La distribución de clases está muy desequilibrada y cambia entre periodos.
- La división de datos es cronológica, no aleatoria, para evitar entrenar con observaciones posteriores a las de evaluación.
- Los resultados finales deben obtenerse ejecutando los notebooks en el entorno local. El repositorio contiene el código y la metodología, no resultados ejecutados y verificados en todos los equipos.
- El rendimiento debe interpretarse con cautela: el conjunto de prueba contiene pocos ejemplos ocupados y procede de un único entorno y periodo.

## Privacidad de los datos

No se deben subir al repositorio datos originales o procesados, credenciales, secretos, configuraciones privadas ni copias de seguridad.
