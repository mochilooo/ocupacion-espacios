# Detección de ocupación de espacios

Proyecto de Machine Learning para estudiar si la ocupación de un espacio puede detectarse a partir de sensores ambientales y eléctricos, y evaluar la estabilidad de esa detección a lo largo del tiempo.

## Pregunta de investigación

¿Hasta qué punto es posible detectar la ocupación de un espacio mediante sensores ambientales y eléctricos, y con qué estabilidad se mantiene esa capacidad cuando cambia el periodo temporal?

El proyecto sigue un proceso de investigación: análisis exploratorio, formulación de hipótesis, diseño de experimentos, comparación de modelos y evaluación crítica de los resultados. No se busca maximizar una métrica aislada.

## Hipótesis

El plan metodológico define seis hipótesis contrastables:

- H1. Las señales de iluminación contienen información predictiva sobre la ocupación.
- H2. Las variables eléctricas aportan información predictiva.
- H3. Los interruptores están asociados a la etiqueta, pero su utilidad puede cambiar con el tiempo.
- H4. La combinación de familias de sensores aporta información complementaria.
- H5. La prevalencia de ocupación y/o el comportamiento de las señales cambia con el tiempo.
- H6. Las variables temporales y dinámicas mejoran la detección frente a lecturas instantáneas.

Las hipótesis son preguntas de investigación, no conclusiones. Cada una debe contrastarse con análisis descriptivo y experimentos en datos de desarrollo.

Consulta [docs/PLAN_METODOLOGICO.md](docs/PLAN_METODOLOGICO.md) para el protocolo, las salvaguardas contra fuga de información y los criterios de mejora.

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
├── model/                 # Modelos y configuraciones locales
└── memoria.ipynb
docs/
└── PLAN_METODOLOGICO.md
```

## Orden de trabajo

1. Coloca el CSV original en `src/data/originales/final_dataset_csv.csv`.
2. Instala las dependencias desde la raíz: `pip install -r requirements.txt`.
3. Ejecuta `01_analisis_exploratorio.ipynb` para comprender los datos, analizar su evolución temporal y formular hipótesis.
4. Ejecuta `02_preparacion_datos.ipynb` para generar particiones cronológicas, crear variables causales y definir grupos de características.
5. Ejecuta `03_entrenamiento_modelos.ipynb` para contrastar hipótesis con experimentos comparables, baselines y validación temporal.
6. `04_evaluacion_final.ipynb` se conserva como registro del experimento histórico; no lo vuelvas a ejecutar para seleccionar modelos. Una evaluación final nueva requerirá datos futuros o un conjunto externo independiente.

Las diferencias y estadísticas móviles deben utilizar exclusivamente observaciones anteriores. Los transformadores y modelos se ajustan solo con los datos de entrenamiento de cada experimento.

## Estado y limitaciones conocidas

El conjunto contiene 230.976 observaciones y 22 columnas, aproximadamente entre el 4 de diciembre de 2023 y el 16 de enero de 2024. La variable objetivo agrupa `ground_truth` en vacío (0) y ocupado (>0), con un fuerte desequilibrio de clases.

El experimento anterior obtuvo métricas globales elevadas en test, pero 159 de sus 162 observaciones positivas se concentraron en el último de cuatro bloques cronológicos. Por ello, ese resultado no demuestra generalización temporal estable. Se conserva como resultado histórico, sin volver a utilizarlo para seleccionar variables, modelos, hiperparámetros o umbrales.

La limitación principal es la falta de periodos independientes y representativos. Para demostrar generalización será necesario obtener nuevos datos y verificar el significado físico y la disponibilidad de los sensores en el escenario de uso.

## Datos y reproducibilidad

Los CSV originales y preparados, los modelos entrenados y los resultados locales están excluidos de Git. No subas datos ni archivos derivados del conjunto de datos.

Las funciones compartidas de preparación tienen pruebas unitarias en `src/tests/test_preparacion.py`. El notebook 03 solo carga entrenamiento y validación; el test histórico no se abre durante la selección. Para ejecutarlas desde la raíz:

```bash
python -m unittest discover -s src/tests -v
```

GitHub Actions ejecuta estas pruebas automáticamente en los eventos de push y pull request hacia `main`.
