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
├── notebooks/             # Cuadernos de trabajo numerados
├── model/
│   └── production/        # Modelo final listo para uso
└── memoria.ipynb          # Memoria resumida del proyecto
```

## Cómo se conectan los notebooks

Los notebooks 01–16 documentan la carga, comprensión, limpieza, análisis, ingeniería y selección de características, además de las métricas.

El notebook 00 ejecuta la preparación común mediante `src/utils/preparacion.py`. Genera una única vez las particiones cronológicas locales. Los notebooks 17–20 cargan esos mismos conjuntos mediante `cargar_particiones`; no vuelven a crear divisiones distintas ni leen el CSV original por su cuenta.

El notebook 18 guarda los hiperparámetros ajustados en un archivo local. Los notebooks 19 y 20 los reutilizan. El notebook 20 guarda el modelo final y su configuración en `src/model/production/`.

## Orden de ejecución

1. Coloca el CSV original en `src/data/originales/final_dataset_csv.csv`.
2. Instala las dependencias desde la raíz: `pip install -r requirements.txt`.
3. Ejecuta los notebooks 01–16 en orden para documentar el análisis.
4. Ejecuta `src/notebooks/00_preparar_datos.ipynb` para generar las particiones compartidas.
5. Ejecuta los notebooks 17–20 en orden.

La división es cronológica: 60 % entrenamiento, 20 % validación y 20 % prueba final. Las características móviles se calculan usando únicamente observaciones anteriores. La prueba final no se utiliza para elegir variables, modelos ni umbrales.

Los CSV originales, preparados, los modelos entrenados y los resultados locales están excluidos de Git. No subas datos ni archivos derivados del conjunto de datos.

## Objetivo y evaluación

La variable objetivo es binaria: vacío (0) y ocupado (1 o más). Debido al desequilibrio de clases, se prioriza Average Precision y se acompañan los resultados de precision, recall, F1, ROC-AUC y matriz de confusión.

Las métricas finales deben obtenerse ejecutando los notebooks en el entorno local. No se incluyen resultados experimentales no verificados.


## Pruebas automáticas

Las funciones compartidas de preparación tienen pruebas unitarias en `src/tests/test_preparacion.py`. Comprueban la generación de características, la ausencia de fuga de información futura, las particiones cronológicas, el objetivo binario y la carga de datos.

Para ejecutarlas localmente desde la raíz del repositorio:

```bash
python -m unittest discover -s src/tests -v
```

GitHub Actions está configurado en `.github/workflows/tests.yml` para ejecutar estas pruebas en los eventos de push y pull request hacia `main`.
