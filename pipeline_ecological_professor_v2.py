#!/usr/bin/env python3
"""
🌍 PIPELINE ECOLÓGICO COMPLETO - Estrategia del Profesor
=======================================================
HERlv1 Clustering → PCA → Ensemble (RF + XGB + LGBM)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score, GridSearchCV
from sklearn.metrics import silhouette_score, davies_bouldin_score, mean_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
plt.rcParams['figure.figsize'] = [12, 8]
plt.rcParams['font.size'] = 10

print("🌍 INICIANDO PIPELINE ECOLÓGICO COMPLETO")
print("=" * 60)

# ================================================================
# 📊 PASO 1: CARGA Y PREPARACIÓN DE DATOS
# ================================================================
print("\n📊 PASO 1: Cargando datos...")

# Cargar dataset principal
df = pd.read_csv('Unified_Train_Base.csv')
print(f"✓ Dataset principal cargado: {df.shape[0]:,} filas × {df.shape[1]} columnas")

# Cargar variables ambientales del archivo original
try:
    print("Cargando variables ambientales...")
    env_data = pd.read_csv('05_EnvParamMeans_GTstudentproject_B.csv')
    print(f"✓ Variables ambientales cargadas: {env_data.shape[0]:,} filas × {env_data.shape[1]} columnas")
    
    # Verificar estructura del archivo ambiental
    print(f"✓ Columnas ambientales: {list(env_data.columns)}")
    
    # El archivo tiene estructura diferente, necesitamos procesar
    # Crear tabla pivotada por sitio y parámetro
    if 'SamplingOperations_code' in env_data.columns:
        # Extraer Site_Code de SamplingOperations_code
        env_data['Site_Code'] = env_data['SamplingOperations_code'].str.split('_').str[0]
        
        # Usar Mean1Y como valor principal y pivotar
        env_pivot = env_data.pivot_table(
            index='Site_Code',
            columns='Parametre_label',
            values='Mean1Y',
            aggfunc='mean'
        ).reset_index()
        
        print(f"✓ Datos ambientales pivotados: {env_pivot.shape[0]:,} sitios × {env_pivot.shape[1]-1} parámetros")
        
        # Merge con datos principales
        original_shape = df.shape
        df = df.merge(env_pivot, on='Site_Code', how='left')
        print(f"✓ Datos combinados: {df.shape[0]:,} filas × {df.shape[1]} columnas")
        
        if df.shape[0] != original_shape[0]:
            print(f"⚠️  Advertencia: Filas perdidas en merge: {original_shape[0] - df.shape[0]}")
    else:
        print("⚠️  Estructura de archivo ambiental no reconocida")
        raise FileNotFoundError
        
except Exception as e:
    print(f"⚠️  Error procesando variables ambientales: {e}")
    print("⚠️  Continuando con solo variables disponibles en dataset principal")

# Verificar datos básicos
print(f"✓ Target 'IBD': {df['IBD'].notna().sum():,} valores válidos")
print(f"✓ HERlv1Name únicos: {df['HERlv1Name'].nunique()}")
print(f"✓ Site_Code únicos: {df['Site_Code'].nunique():,}")

# ================================================================
# 🗂️ PASO 2: CREAR PERFILES POR HERlv1 (22 ECORREGIONES)
# ================================================================
print("\n🗂️ PASO 2: Creando perfiles por HERlv1...")

# Identificar variables ambientales (excluyendo Status para evitar data leakage)
all_cols = df.columns.tolist()
exclude_keywords = ['status', 'ibd', 'sampling', 'code', 'name', 'watershed']
env_vars = []

for col in all_cols:
    if not any(keyword in col.lower() for keyword in exclude_keywords):
        if col not in ['Longitude_Lambert93', 'Latitude_Lambert93', 'CodeDepartement']:
            if df[col].dtype in ['float64', 'int64']:  # Solo variables numéricas
                env_vars.append(col)

print(f"✓ Variables ambientales identificadas: {len(env_vars)}")
if len(env_vars) > 0:
    print(f"   Primeras variables: {env_vars[:5]}...")
else:
    # Fallback a variables básicas disponibles
    env_vars = ['Altitude', 'Longitude_Lambert93', 'Latitude_Lambert93']
    print(f"✓ Usando variables básicas disponibles: {env_vars}")

# Crear perfiles por HERlv1
her_profiles = []

for her in df['HERlv1Name'].unique():
    her_data = df[df['HERlv1Name'] == her][env_vars]
    
    profile = {
        'HERlv1Name': her,
        'n_samples': len(her_data),
        'n_sites': df[df['HERlv1Name'] == her]['Site_Code'].nunique()
    }
    
    # Estadísticas por variable ambiental
    for var in env_vars:
        if var in her_data.columns and her_data[var].notna().sum() > 0:
            profile[f'{var}_mean'] = her_data[var].mean()
            profile[f'{var}_std'] = her_data[var].std()
            profile[f'{var}_median'] = her_data[var].median()
        else:
            profile[f'{var}_mean'] = 0
            profile[f'{var}_std'] = 0
            profile[f'{var}_median'] = 0
    
    her_profiles.append(profile)

her_df = pd.DataFrame(her_profiles)
print(f"✓ Perfiles HER creados: {len(her_df)} ecorregiones")
print(f"✓ Variables de perfil: {len([c for c in her_df.columns if '_mean' in c])} estadísticas por variable")

# Guardar perfiles
her_df.to_csv('her_profiles.csv', index=False)
print("✓ Perfiles guardados: her_profiles.csv")

# ================================================================
# 📊 PASO 3: NORMALIZACIÓN Y PREPARACIÓN PARA CLUSTERING
# ================================================================
print("\n📊 PASO 3: Normalizando datos para clustering...")

# Seleccionar features para clustering (solo estadísticas, no metadatos)
feature_cols = [col for col in her_df.columns if any(stat in col for stat in ['_mean', '_std', '_median'])]
X_cluster = her_df[feature_cols].fillna(0)

print(f"✓ Features para clustering: {len(feature_cols)}")
print(f"✓ Datos de clustering: {X_cluster.shape}")

# Normalizar
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

print(f"✓ Datos normalizados: {X_scaled.shape}")

# Guardar datos escalados
scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
scaled_df['HERlv1Name'] = her_df['HERlv1Name']
scaled_df.to_csv('her_profiles_scaled.csv', index=False)
print("✓ Datos escalados guardados: her_profiles_scaled.csv")

# ================================================================
# 🔍 PASO 4: VALIDACIÓN DE CLUSTERING (K-MEANS + DBSCAN)
# ================================================================
print("\n🔍 PASO 4: Validando algoritmos de clustering...")

clustering_results = []

# K-Means con diferentes K
print("Probando K-Means...")
for k in range(2, min(8, len(her_df))):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    
    if len(set(labels)) > 1:  # Verificar que hay múltiples clusters
        sil_score = silhouette_score(X_scaled, labels)
        db_score = davies_bouldin_score(X_scaled, labels)
        
        clustering_results.append({
            'algorithm': 'KMeans',
            'params': f'k={k}',
            'n_clusters': len(set(labels)),
            'silhouette': sil_score,
            'davies_bouldin': db_score
        })
        
        print(f"   K={k}: {len(set(labels))} clusters, Silhouette={sil_score:.3f}")

# DBSCAN con diferentes parámetros
print("Probando DBSCAN...")
eps_values = [0.5, 1.0, 1.5, 2.0, 2.15, 2.5]
min_samples_values = [2, 3, 4]

for eps in eps_values:
    for min_samples in min_samples_values:
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(X_scaled)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters > 1:
            # Solo calcular métricas si hay múltiples clusters válidos
            valid_mask = labels != -1
            if sum(valid_mask) > n_clusters:
                sil_score = silhouette_score(X_scaled[valid_mask], labels[valid_mask])
                db_score = davies_bouldin_score(X_scaled[valid_mask], labels[valid_mask])
                
                clustering_results.append({
                    'algorithm': 'DBSCAN',
                    'params': f'eps={eps}, min_samples={min_samples}',
                    'n_clusters': n_clusters,
                    'silhouette': sil_score,
                    'davies_bouldin': db_score,
                    'n_noise': sum(labels == -1)
                })
                
                print(f"   eps={eps}, min_samples={min_samples}: {n_clusters} clusters, "
                      f"Silhouette={sil_score:.3f}, Noise={sum(labels == -1)}")

# Guardar resultados de clustering
results_df = pd.DataFrame(clustering_results)
if len(results_df) > 0:
    results_df.to_csv('clustering_validation_results.csv', index=False)
    print(f"✓ Resultados de validación guardados: {len(results_df)} configuraciones probadas")
    
    # Mostrar mejores resultados
    print("\n🏆 Mejores configuraciones por algoritmo:")
    for algo in results_df['algorithm'].unique():
        algo_results = results_df[results_df['algorithm'] == algo]
        best = algo_results.loc[algo_results['silhouette'].idxmax()]
        print(f"   {algo}: {best['params']} (Silhouette: {best['silhouette']:.3f})")
else:
    print("⚠️  No se encontraron configuraciones válidas de clustering")

# ================================================================
# 🎯 PASO 5: APLICAR MEJOR CLUSTERING
# ================================================================
print("\n🎯 PASO 5: Aplicando mejor configuración de clustering...")

if len(results_df) > 0:
    # Seleccionar mejor configuración global
    best_config = results_df.loc[results_df['silhouette'].idxmax()]
    print(f"✓ Mejor configuración: {best_config['algorithm']} - {best_config['params']}")
    print(f"   Silhouette Score: {best_config['silhouette']:.3f}")
    print(f"   Davies-Bouldin Score: {best_config['davies_bouldin']:.3f}")
    
    # Aplicar clustering
    if best_config['algorithm'] == 'KMeans':
        k = int(best_config['params'].split('=')[1])
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
    else:  # DBSCAN
        params = best_config['params'].replace(' ', '').split(',')
        eps = float(params[0].split('=')[1])
        min_samples = int(params[1].split('=')[1])
        model = DBSCAN(eps=eps, min_samples=min_samples)
    
    cluster_labels = model.fit_predict(X_scaled)
    
else:
    # Fallback a K-means simple
    print("⚠️  Usando K-means con k=3 como fallback")
    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = model.fit_predict(X_scaled)

# Agregar clusters a datos HER
her_df['HER_Cluster'] = cluster_labels
print(f"✓ Clusters asignados: {len(set(cluster_labels))} grupos")

# Mostrar distribución de clusters
cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
print("✓ Distribución de clusters:")
for cluster_id, count in cluster_counts.items():
    if cluster_id == -1:
        print(f"   Noise: {count} HERs")
    else:
        print(f"   Cluster {cluster_id}: {count} HERs")

# Guardar clustering
her_df.to_csv('her_clusters_final.csv', index=False)
print("✓ Clustering guardado: her_clusters_final.csv")

# ================================================================
# 🔄 PASO 6: APLICAR PCA PARA REDUCCIÓN DIMENSIONAL
# ================================================================
print("\n🔄 PASO 6: Aplicando PCA...")

# PCA para retener 95% de varianza
pca = PCA(n_components=0.95, random_state=42)
X_pca = pca.fit_transform(X_scaled)

print(f"✓ PCA aplicado: {X_scaled.shape[1]} → {X_pca.shape[1]} componentes")
print(f"✓ Varianza retenida: {pca.explained_variance_ratio_.sum():.1%}")

# Crear DataFrame con componentes PCA
pca_cols = [f'PCA_{i+1}' for i in range(X_pca.shape[1])]
pca_df = pd.DataFrame(X_pca, columns=pca_cols)
pca_df['HERlv1Name'] = her_df['HERlv1Name']
pca_df['HER_Cluster'] = her_df['HER_Cluster']

# Guardar PCA
pca_df.to_csv('her_pca_components.csv', index=False)
print("✓ Componentes PCA guardados: her_pca_components.csv")

# Mostrar importancia de componentes
print("\n📊 Varianza explicada por componente:")
for i, var_exp in enumerate(pca.explained_variance_ratio_[:5]):
    print(f"   PC{i+1}: {var_exp:.1%}")

# ================================================================
# 🚀 PASO 7: PREPARAR DATOS PARA MODELO FINAL
# ================================================================
print("\n🚀 PASO 7: Preparando datos para modelo...")

# Fusionar información de clusters y PCA con dataset original
df_model = df.merge(her_df[['HERlv1Name', 'HER_Cluster']], on='HERlv1Name', how='left')
df_model = df_model.merge(pca_df, on='HERlv1Name', how='left')

print(f"✓ Dataset final: {df_model.shape[0]:,} filas × {df_model.shape[1]} columnas")

# Seleccionar features para modelo (evitando data leakage)
feature_columns = []

# Variables básicas (sin Status)
basic_features = ['Altitude', 'Longitude_Lambert93', 'Latitude_Lambert93']
for feat in basic_features:
    if feat in df_model.columns:
        feature_columns.append(feat)

# Streamsize (categórica)
if 'Streamsize' in df_model.columns:
    # One-hot encoding para Streamsize
    streamsize_dummies = pd.get_dummies(df_model['Streamsize'], prefix='Streamsize')
    df_model = pd.concat([df_model, streamsize_dummies], axis=1)
    feature_columns.extend(streamsize_dummies.columns.tolist())

# Cluster HER
feature_columns.append('HER_Cluster')

# Componentes PCA
feature_columns.extend(pca_cols)

print(f"✓ Features seleccionadas: {len(feature_columns)}")
print(f"   Básicas: {len([f for f in feature_columns if f in basic_features])}")
print(f"   Streamsize: {len([f for f in feature_columns if 'Streamsize' in f])}")
print(f"   HER Cluster: 1")
print(f"   PCA: {len(pca_cols)}")

# Preparar X e y
X = df_model[feature_columns].fillna(0)
y = df_model['IBD'].values
groups = df_model['Site_Code'].values

print(f"✓ Matriz X: {X.shape}")
print(f"✓ Vector y: {len(y)} valores")
print(f"✓ Groups: {len(set(groups))} sitios únicos")

# ================================================================
# 🎯 PASO 8: ENTRENAR ENSEMBLE DE MODELOS
# ================================================================
print("\n🎯 PASO 8: Entrenando ensemble de modelos...")

# Definir modelos base
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

xgb_model = xgb.XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

lgb_model = lgb.LGBMRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

# Crear ensemble
ensemble = VotingRegressor([
    ('rf', rf_model),
    ('xgb', xgb_model),
    ('lgb', lgb_model)
])

print("✓ Modelos definidos: RandomForest + XGBoost + LightGBM")

# ================================================================
# 📊 PASO 9: VALIDACIÓN CRUZADA CON GROUPKFOLD
# ================================================================
print("\n📊 PASO 9: Validación cruzada por sitios...")

# GroupKFold para evitar data leakage espacial
gkf = GroupKFold(n_splits=5)

# Evaluar modelos individuales
models = {
    'RandomForest': rf_model,
    'XGBoost': xgb_model,
    'LightGBM': lgb_model,
    'Ensemble': ensemble
}

results = {}

for name, model in models.items():
    print(f"\nEvaluando {name}...")
    
    # Validación cruzada
    mae_scores = -cross_val_score(model, X, y, groups=groups, cv=gkf, 
                                 scoring='neg_mean_absolute_error', n_jobs=-1)
    r2_scores = cross_val_score(model, X, y, groups=groups, cv=gkf, 
                               scoring='r2', n_jobs=-1)
    
    results[name] = {
        'MAE_mean': mae_scores.mean(),
        'MAE_std': mae_scores.std(),
        'R2_mean': r2_scores.mean(),
        'R2_std': r2_scores.std()
    }
    
    print(f"   MAE: {mae_scores.mean():.3f} ± {mae_scores.std():.3f}")
    print(f"   R²:  {r2_scores.mean():.3f} ± {r2_scores.std():.3f}")

# ================================================================
# 📈 PASO 10: RESULTADOS FINALES Y VISUALIZACIONES
# ================================================================
print("\n📈 PASO 10: Generando resultados finales...")

# Guardar resultados del modelo
results_df = pd.DataFrame(results).T
results_df.to_csv('model_performance_final.csv')
print("✓ Resultados guardados: model_performance_final.csv")

# Entrenar modelo final en todos los datos
print("\nEntrenando modelo final...")
ensemble.fit(X, y)
print("✓ Ensemble final entrenado")

# Crear visualizaciones
print("\nGenerando visualizaciones...")

# 1. Comparación de modelos
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
models_names = list(results.keys())
mae_means = [results[m]['MAE_mean'] for m in models_names]
mae_stds = [results[m]['MAE_std'] for m in models_names]

bars1 = plt.bar(models_names, mae_means, yerr=mae_stds, capsize=5, alpha=0.7)
plt.title('Mean Absolute Error por Modelo')
plt.ylabel('MAE')
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)

plt.subplot(1, 2, 2)
r2_means = [results[m]['R2_mean'] for m in models_names]
r2_stds = [results[m]['R2_std'] for m in models_names]

bars2 = plt.bar(models_names, r2_means, yerr=r2_stds, capsize=5, alpha=0.7, color='green')
plt.title('R² Score por Modelo')
plt.ylabel('R²')
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('images/model_comparison_final.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Distribución de clusters HER
plt.figure(figsize=(10, 6))
cluster_counts = her_df['HER_Cluster'].value_counts().sort_index()
bars = plt.bar(range(len(cluster_counts)), cluster_counts.values, alpha=0.7)
plt.title('Distribución de HERs por Cluster')
plt.xlabel('Cluster ID')
plt.ylabel('Número de HERs')
plt.xticks(range(len(cluster_counts)), [f'Cluster {i}' if i != -1 else 'Noise' for i in cluster_counts.index])
plt.grid(axis='y', alpha=0.3)

# Agregar valores en las barras
for bar, count in zip(bars, cluster_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             str(count), ha='center', va='bottom')

plt.tight_layout()
plt.savefig('images/her_clusters_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Varianza explicada por PCA
plt.figure(figsize=(10, 6))
cumvar = np.cumsum(pca.explained_variance_ratio_)
plt.plot(range(1, len(cumvar)+1), cumvar, 'bo-', alpha=0.7)
plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.7, label='95% varianza')
plt.title('Varianza Explicada Acumulada por PCA')
plt.xlabel('Número de Componentes')
plt.ylabel('Varianza Explicada Acumulada')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('images/pca_variance_explained.png', dpi=300, bbox_inches='tight')
plt.close()

print("✓ Visualizaciones guardadas en images/")

# Resumen final
print("\n" + "="*60)
print("🎯 RESUMEN FINAL DEL PIPELINE")
print("="*60)
print(f"📊 Datos procesados: {len(df):,} muestras de {df['Site_Code'].nunique():,} sitios")
print(f"🗂️  HERs analizadas: {len(her_df)} ecorregiones")
print(f"🔍 Clusters identificados: {len(set(cluster_labels))} grupos")
print(f"🔄 PCA: {X_scaled.shape[1]} → {X_pca.shape[1]} componentes ({pca.explained_variance_ratio_.sum():.1%} varianza)")
print(f"🎯 Features finales: {len(feature_columns)}")
print(f"📈 Mejor modelo: {min(results.keys(), key=lambda x: results[x]['MAE_mean'])}")
print(f"📈 Mejor MAE: {min(results[m]['MAE_mean'] for m in results.keys()):.3f}")
print(f"📈 Mejor R²: {max(results[m]['R2_mean'] for m in results.keys()):.3f}")

print("\n✅ PIPELINE COMPLETADO CON ÉXITO")
print("✅ Archivos generados:")
print("   - her_profiles.csv")
print("   - her_profiles_scaled.csv") 
print("   - clustering_validation_results.csv")
print("   - her_clusters_final.csv")
print("   - her_pca_components.csv")
print("   - model_performance_final.csv")
print("   - images/model_comparison_final.png")
print("   - images/her_clusters_distribution.png") 
print("   - images/pca_variance_explained.png")

print(f"\n🚀 Modelo ensemble listo para predicciones en test set!")