# Datos locales

Copia el archivo original en `src/data/originales/final_dataset_csv.csv`.

Ejecuta `src/notebooks/02_preparacion_datos.ipynb` para generar las particiones oficiales:
- `train.csv`
- `validation.csv`
- `test.csv`

Estos archivos contienen características derivadas y la variable objetivo binaria `ocupado`. Todos los CSV están excluidos de Git. No subas datos originales ni transformados.

La preparación también genera `procesados/train_undersampling_5_1.csv` como copia de `train.csv`, conservando todos los ocupados y seleccionando cinco vacíos por cada uno. Se usa una semilla fija para que el muestreo sea reproducible. Validación y test no se modifican.
