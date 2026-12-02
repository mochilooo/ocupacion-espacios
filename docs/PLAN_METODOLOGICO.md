# Revisión metodológica del proyecto

## 1. Pregunta de investigación

¿Hasta qué punto es posible detectar la ocupación de un espacio a partir de sensores ambientales y eléctricos, y con qué estabilidad se mantiene esa capacidad cuando cambia el periodo temporal?

El objetivo no es maximizar una métrica aislada. Se busca construir una evaluación reproducible, explicar qué señales aportan información y determinar los límites de generalización temporal.

## 2. Estado de partida y salvaguarda de resultados

El experimento anterior comparó Dummy, regresión logística y Random Forest. El Random Forest obtuvo resultados globales elevados en el conjunto de prueba, pero la distribución de positivos fue muy desigual entre los cuatro bloques cronológicos: 0, 2, 1 y 159. Por tanto, el resultado global está dominado por el último bloque y no demuestra estabilidad temporal.

Ese test ya ha sido observado. Se conserva como resultado histórico y no se reutilizará para seleccionar variables, modelos, hiperparámetros, umbrales ni decisiones de diseño. Cualquier nuevo desarrollo se basará en entrenamiento y validación. La confirmación independiente requerirá datos futuros o un conjunto externo nuevo.

## 3. Hipótesis de investigación

Las hipótesis siguientes son provisionales. El EDA debe aportar evidencia descriptiva y los experimentos de entrenamiento/validación deben contrastarlas. Una asociación no demuestra causalidad.

| ID | Hipótesis | Evidencia descriptiva | Experimento para contrastarla |
|---|---|---|---|
| H1 | Las señales de iluminación contienen información predictiva sobre la ocupación. | Comparar distribuciones y evolución temporal de lux por clase, además de su estabilidad entre periodos. | Entrenar con iluminación únicamente y comparar con el baseline y con otros grupos, usando los mismos cortes temporales. |
| H2 | Las variables eléctricas aportan información predictiva independiente. | Comparar distribuciones por clase, correlaciones y estabilidad temporal de las señales eléctricas. | Entrenar con variables eléctricas únicamente y medir su rendimiento por ventana temporal. |
| H3 | Los estados de interruptores están asociados a la etiqueta, pero su utilidad puede cambiar con el tiempo. | Tasas de ocupación condicionadas por cada estado y comparación por periodos. | Comparar modelos con interruptores, sin interruptores y solo interruptores; comprobar cambios de rendimiento entre ventanas. |
| H4 | La combinación de familias de sensores aporta información complementaria. | Analizar relaciones entre familias y cambios de distribución. | Ablación controlada: cada familia por separado, combinaciones y modelo completo. |
| H5 | El comportamiento de las señales y/o la prevalencia de ocupación cambia con el tiempo. | Evolución de prevalencia, distribuciones, ausencias y estados de sensores por ventanas cronológicas. | Validación temporal con varias ventanas consecutivas; informar métricas y prevalencia en cada una. |
| H6 | Las variables temporales y de contexto mejoran la detección frente a las lecturas instantáneas. | Analizar patrones por hora y día, sin interpretar patrones como causalidad. | Comparar lecturas instantáneas frente a lecturas más variables temporales y estadísticas móviles causales. |

### Criterio de contraste

Una hipótesis se considerará respaldada solo si el patrón se observa en los datos de desarrollo y el experimento correspondiente mejora o explica el comportamiento en validación. Se informarán diferencias entre ventanas y la incertidumbre derivada del bajo número de positivos. Si no hay positivos en una ventana, Average Precision no está definida y no se sustituirá por cero.

## 4. Protocolo de datos y prevención de fuga

1. Ordenar por marca temporal y conservar el orden estable en empates.
2. Mantener `ground_truth` y la marca temporal fuera de los predictores, salvo transformaciones temporales justificadas.
3. Definir `ocupado = 1` cuando `ground_truth > 0`; documentar que se agrupan los niveles originales 1–4.
4. Mantener el test observado como evaluación histórica cerrada. No volver a consultarlo durante el nuevo ciclo de selección.
5. Usar cortes cronológicos. No barajar observaciones.
6. Las diferencias y ventanas móviles deben usar exclusivamente observaciones anteriores. Para ventanas temporales se debe excluir la observación actual y respetar los timestamps reales (por ejemplo, `rolling(..., closed="left")`), especialmente si el muestreo es irregular. Calcular contexto histórico anterior al inicio de una partición es admisible si reproduce el escenario real de inferencia; nunca se usarán observaciones futuras.
7. Ajustar imputadores, escaladores, selección y modelos exclusivamente con el subconjunto de entrenamiento de cada experimento. El notebook 03 carga únicamente train y validation mediante `cargar_particiones_desarrollo`; no necesita abrir `test.csv`.
8. Comparar modelos y familias de variables sobre exactamente las mismas ventanas y métricas.
9. No eliminar variables por correlación o importancia sin documentar el motivo y contrastar el efecto en validación.

## 5. Diseño experimental

### 5.1 Baselines

- DummyClassifier como referencia mínima.
- Regresión logística como modelo lineal interpretable.
- Random Forest como modelo no lineal de referencia.
- Modelos de boosting (por ejemplo, HistGradientBoosting, XGBoost o LightGBM) solo si las dependencias están disponibles y la comparación puede hacerse con el mismo protocolo.

### 5.2 Experimentos por familias

- Ambientales: CO₂, humedad, temperatura, iluminación y sonido.
- Eléctricas: corriente, potencia y tensión.
- Interruptores: estados de canales y LED.
- Temporales: hora, día y variables cíclicas.
- Dinámicas: cambios y estadísticas móviles causales.
- Combinaciones: familias individuales, combinaciones justificadas y conjunto completo.

Se debe verificar primero el significado físico de cada variable y su disponibilidad real en el momento de predecir. Si una señal es consecuencia directa de la forma de construir la etiqueta o no estaría disponible en producción, se excluirá justificadamente.

### 5.3 Validación temporal

La validación se dividirá en varias ventanas cronológicas consecutivas. Antes de calcular métricas se mostrará el número de positivos y la prevalencia de cada ventana. No se aceptará una métrica agregada como única evidencia cuando los positivos estén concentrados en pocos periodos.

Si las ventanas disponibles no contienen suficientes positivos para una comparación informativa, se declarará la limitación y se solicitarán nuevos datos. No se alterará el orden temporal ni se recurrirá a particiones aleatorias para ocultar el problema.

### 5.4 Métricas

- Principal: Average Precision, siempre acompañada de la prevalencia de la ventana.
- Complementarias: precision, recall, F1, ROC-AUC cuando existan ambas clases, balanced accuracy y matriz de confusión.
- Diagnóstico: falsos positivos y falsos negativos por ventana.
- Si se dispone de una definición fiable de episodios: métricas a nivel de episodio y falsas alarmas por unidad de tiempo.

Accuracy no será la métrica principal por el fuerte desequilibrio de clases.

## 6. Selección del umbral

El umbral se elegirá exclusivamente con validación y según un criterio definido antes de mirar los resultados: F1 o, preferiblemente si se conocen los costes operativos, un compromiso explícito entre falsas alarmas y ocupaciones no detectadas. Se documentará la curva precision-recall y el efecto del umbral.

## 7. Criterios para considerar una mejora

Un modelo nuevo no se considerará mejor solo por superar la AP global. Debe:

- superar al baseline de forma consistente en ventanas comparables;
- mantener un comportamiento razonable en periodos distintos;
- no depender exclusivamente de una única familia de señales inestable;
- no utilizar información futura ni variables no disponibles al predecir;
- mostrar un compromiso de errores adecuado al uso previsto;
- ser reproducible y tener sus limitaciones documentadas.

## 8. Estructura de trabajo revisada

1. `01_analisis_exploratorio.ipynb`: comprensión del problema, calidad de datos, análisis temporal, hipótesis y evidencia descriptiva. No se utilizará el test para tomar decisiones.
2. `02_preparacion_datos.ipynb`: particiones de desarrollo, ingeniería causal, definición de grupos de características y comprobaciones de fuga.
3. `03_experimentacion_modelos.ipynb`: baselines, experimentos por hipótesis y familias de variables, validación temporal, ajuste y selección.
4. `04_evaluacion_final.ipynb`: informe histórico de solo lectura, sin celdas ejecutables. Una evaluación futura deberá implementarse en un cuaderno separado y utilizar un conjunto independiente nuevo.
5. `memoria.ipynb`: pregunta, hipótesis, método, experimentos, resultados, discusión y limitaciones.

## 9. Condición pendiente crítica

Los datos disponibles abarcan aproximadamente seis semanas y presentan una concentración temporal muy fuerte de las observaciones ocupadas. Para demostrar generalización real hace falta obtener nuevos periodos representativos, comprobar la semántica de `ground_truth` y confirmar qué sensores estarían disponibles en el escenario de uso.
