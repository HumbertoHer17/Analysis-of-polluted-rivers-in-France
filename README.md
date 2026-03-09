# Datathon 2024 — Predicción de Calidad Ecológica de Ríos con Diatomeas

## Descripción

Proyecto de Machine Learning desarrollado para el **Datathon 2024**, cuyo objetivo es predecir el estado de calidad ecológica de ríos en Francia (**IBD — Índice Biológico de Diatomeas**) a partir de inventarios de diatomeas bentónicas y parámetros ambientales.

Se clasifica cada operación de muestreo en una de **5 clases ordinales**: Bad, Poor, Moderate, Good, High — siguiendo la Directiva Marco del Agua de la Unión Europea.

## Datos

Los datos provienen de la base de datos pública **Naïades** y abarcan ~50,000 operaciones de muestreo (2007–2023) en más de 8,000 sitios de ríos en Francia. Consisten en 7 archivos CSV interrelacionados:

| Archivo | Contenido |
|---------|-----------|
| `01` | Inventarios de diatomeas (abundancias por especie y muestreo) |
| `02` | Información de sitios (coordenadas, cuenca, hidroecoregión, altitud) |
| `03_train/test` | **Variable objetivo** — IBD score e IBD_EQR_Status |
| `04` | Estado de presiones antrópicas (nitrógeno, fósforo, pesticidas) |
| `05` | Medias de parámetros ambientales (pH, nutrientes, etc.) |
| `06` | Metadatos de parámetros (unidades, umbrales) |
| `07` | Mapeo código ↔ nombre taxonómico |

> **Nota:** Los archivos CSV originales no se incluyen en el repositorio por su tamaño (~500 MB total). Solo se incluye el archivo de predicciones finales.

## Resultados

| Métrica | Valor |
|---------|-------|
| **Accuracy (clasificación 5 clases)** | **88.15%** |
| **F1-score macro** | **0.88** |
| R² (regresión IBD, CV) | 83.68% ± 0.43% |
| Mejor modelo individual | XGBoost (R² = 83.60%) |

## Pipeline

```
Datos crudos (01-07)
  → Limpieza y merge (advanced_cleaner_v2.py)
    → Feature Engineering (feature_engineering_intensivo.py)
      → Ultra Feature Engineering (ultra_feature_engineering.py)
        → Ensemble de modelos (ensemble_avanzado.py / ensemble_optimizado.py)
          → Predicciones finales (predict.csv)
```

## Estructura del Proyecto

```
├── advanced_cleaner_v2.py              # Limpieza de datos y preparación
├── feature_engineering_intensivo.py    # Ingeniería de características (Shannon, OOF target encoding, PCA)
├── ultra_feature_engineering.py        # Selección multi-método y features polinomiales
├── target_encoding_ecological.py       # Target encoding con validación OOF por región
├── ecological_pipeline_complete.py     # Pipeline completo (limpieza → PCA → clustering → modelos)
├── pipeline_ecological_professor_v2.py # Pipeline con clustering HER y ensemble
├── ensemble_avanzado.py                # Ensemble avanzado (LightGBM + XGBoost + CatBoost + RF)
├── ensemble_optimizado.py              # Ensemble con selección de features optimizada
├── ensemble_metricas_reales.py         # Evaluación con métricas reales (sin overfitting)
├── hyperparameter_tuning_lightgbm.py   # Optimización Bayesiana con Optuna
├── strategy_ultra_combined.py          # Estrategia combinada de todas las técnicas
├── notebooks/
│   ├── busqueda_hiperparametros_optuna_93pct.ipynb  # Búsqueda Optuna (objetivo 93%)
│   └── send_predictions.ipynb                        # Envío de predicciones
├── data/
│   └── predict.csv                     # Predicciones finales del modelo
└── .gitignore
```

## Modelos Utilizados

- **LightGBM** — Modelo principal, mejor relación velocidad-accuracy
- **XGBoost** — Complementario, mejor R² individual
- **CatBoost** — Manejo robusto de variables categóricas
- **Random Forest / Extra Trees** — Diversidad en ensembles
- **Ridge / ElasticNet** — Meta-learners para stacking

## Técnicas Clave

- **GroupKFold por Site_Code** — Evita fuga de datos entre sitios
- **StratifiedKFold k=5** — Mantiene balance de clases
- **OOF Target Encoding** — Por HERlvl1, HERlvl2, Watershed (sin fuga)
- **PCA** — Reducción de dimensionalidad en perfiles HER
- **DBSCAN / KMeans** — Clustering de eco-regiones como features
- **Índice de Diversidad de Shannon** — Calculado desde inventarios de diatomeas
- **Optuna** — Optimización Bayesiana (400+ trials)
- **Stacking + Blending** — Ensembles multi-nivel con meta-learner Ridge
- **Interacciones polinomiales** — Features de 2° orden selectivas

## Requisitos

```
pandas
numpy
scikit-learn
lightgbm
xgboost
catboost
optuna
matplotlib
seaborn
```

## Uso

1. Colocar los 7 archivos CSV originales en el directorio raíz
2. Ejecutar la limpieza de datos:
   ```bash
   python advanced_cleaner_v2.py
   ```
3. Generar features:
   ```bash
   python feature_engineering_intensivo.py
   ```
4. Entrenar y evaluar modelos:
   ```bash
   python ensemble_avanzado.py
   ```

## Autores

Proyecto desarrollado en el marco del Datathon 2024.

## Licencia

Este proyecto es de uso académico.
