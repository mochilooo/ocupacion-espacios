# Ocupación de espacios

Proyecto de Machine Learning para detectar si un espacio está ocupado a partir de sensores ambientales y eléctricos.

## Estructura

```text
src/
├── utils/                 # Funciones reutilizables
├── data/                  # Datos locales; no se publican
│   ├── originales/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── notebooks/
│   ├── 01_analisis_exploratorio.ipynb
│   ├── 02_preparacion_datos.ipynb
│   ├── 03_entrenamiento_modelos.ipynb
│   └── 04_evaluacion_final.ipynb
├── model/
│   └── production/        # Modelo final listo para uso
└── memoria.ipynb          # Memoria resumida del proyecto
```

## Orden de ejecución

1. Coloca el CSV original en `src/data/originales/final_dataset_csv.csv`.
2. Instala las dependencias desde la raíz: `pip install -r requirements.txt`.
3. Ejecuta `01_analisis_exploratorio.ipynb` para cargar y comprender los datos, definir el objetivo y realizar el análisis exploratorio.
4. Ejecuta `02_preparacion_datos.ipynb`. Genera las particiones cronológicas locales y trabaja la ingeniería y selección de características.
5. Ejecuta `03_entrenamiento_modelos.ipynb` para comparar modelos y ajustar hiperparámetros utilizando entrenamiento y validación. Revisa también los diagnósticos temporales de los apartados 19.3.1–19.3.4, incluida la ablación de interruptores e iluminación. No cierres la selección si aparecen cambios de régimen sin explicar.
6. Ejecuta `04_evaluacion_final.ipynb` una sola vez, cuando la selección esté cerrada y hayas revisado los diagnósticos. El cuaderno exige el archivo local `src/model/parametros_ajustados.json`, generado en el bloque 18 del notebook 03; no sustituye silenciosamente los hiperparámetros ajustados por valores predeterminados. Evalúa sobre test y guarda el modelo y su configuración en `src/model/production/`.

La división es cronológica: 60 % entrenamiento, 20 % validación y 20 % prueba final. Las características móviles se calculan usando únicamente observaciones anteriores. La prueba final no se utiliza para elegir variables, modelos ni umbrales.

Los CSV originales y preparados, los modelos entrenados y los resultados locales están excluidos de Git. No subas datos ni archivos derivados del conjunto de datos.

## Objetivo y evaluación

La variable objetivo es binaria: vacío (0) y ocupado (1 o más). Debido al desequilibrio de clases, se prioriza Average Precision y se acompañan los resultados de precision, recall, F1, ROC-AUC y matriz de confusión.

Las métricas finales deben obtenerse ejecutando los notebooks en el entorno local. No se incluyen resultados experimentales no verificados.

## Pruebas automáticas

Las funciones compartidas de preparación tienen pruebas unitarias en `src/tests/test_preparacion.py`. Para ejecutarlas desde la raíz:

```bash
python -m unittest discover -s src/tests -v
```

GitHub Actions ejecuta estas pruebas automáticamente en los eventos de push y pull request hacia `main`.
