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

## Flujo de trabajo

Los notebooks 01–14 documentan la carga, comprensión, limpieza, análisis e ingeniería de características. Las funciones comunes están en `src/utils/preparacion.py`.

El notebook 00 genera las particiones comunes. Los notebooks 17–20 cargan esos mismos conjuntos mediante `cargar_particiones`; no vuelven a crear divisiones distintas ni leen el CSV original por su cuenta.

La división es cronológica:
- 60 % entrenamiento.
- 20 % validación.
- 20 % prueba final.

Las características móviles se calculan usando únicamente observaciones anteriores. La prueba final no se utiliza para elegir variables, modelos ni umbrales.

## Preparación

1. Coloca el CSV original en `src/data/originales/final_dataset_csv.csv`.
2. Instala las dependencias desde la raíz: `pip install -r requirements.txt`.
3. Ejecuta `src/notebooks/00_preparar_datos.ipynb` para generar los tres CSV locales.
4. Ejecuta los notebooks en orden.

Los CSV originales, preparados, los modelos entrenados y los resultados locales están excluidos de Git. No subas datos ni archivos derivados del conjunto de datos.

## Objetivo y evaluación

La variable objetivo es binaria: vacío (0) y ocupado (1 o más). Debido al desequilibrio de clases, se prioriza Average Precision y se acompañan los resultados de precision, recall, F1, ROC-AUC y matriz de confusión.

Las métricas finales deben obtenerse ejecutando los notebooks en el entorno local. No se incluyen resultados experimentales no verificados.
