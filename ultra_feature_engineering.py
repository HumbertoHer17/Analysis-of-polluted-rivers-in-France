#!/usr/bin/env python3
"""
🚀 FEATURE ENGINEERING ULTRA-AVANZADO - OBJETIVO 90% PRECISION
===============================================================
Técnicas avanzadas para maximizar precisión desde 80.3% hacia 90%:

1. Feature Selection Automática con múltiples métodos
2. Transformaciones no lineales inteligentes  
3. Interacciones de alto orden selectivas
4. Meta-features y clustering avanzado
5. Ensemble de representaciones

Entrada: X_train_engineered.csv, y_train_engineered.csv (80.3% base)
Objetivo: Generar dataset ultra-optimizado para 90% precisión
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, KBinsDiscretizer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import lightgbm as lgb
from itertools import combinations
import warnings
import time
warnings.filterwarnings('ignore')

print("🚀 FEATURE ENGINEERING ULTRA-AVANZADO - OBJETIVO 90%")
print("="*70)

# ================================================================
# 📊 PASO 1: CARGAR DATOS BASE (80.3% PRECISION)
# ================================================================
print("\n📊 PASO 1: Cargando datos base con 80.3% precisión...")

X_train = pd.read_csv('X_train_engineered.csv')
y_train = pd.read_csv('y_train_engineered.csv').squeeze()
X_test = pd.read_csv('X_test_engineered.csv')

print(f"✓ X_train: {X_train.shape[0]:,} × {X_train.shape[1]} features")
print(f"✓ y_train: {len(y_train):,} valores")
print(f"✓ X_test: {X_test.shape[0]:,} × {X_test.shape[1]} features")

# Cargar importancia de features del pipeline anterior
try:
    feature_importance = pd.read_csv('feature_importance_engineered.csv')
    top_features = feature_importance.head(50)['feature'].tolist()
    print(f"✓ Top {len(top_features)} features identificadas")
except:
    # Si no existe, usar todas las features
    top_features = X_train.columns.tolist()
    print("⚠️ Usando todas las features (sin importancia previa)")

# ================================================================
# 🔍 PASO 2: FEATURE SELECTION AUTOMÁTICA MULTI-MÉTODO
# ================================================================
print("\n🔍 PASO 2: Feature Selection automática multi-método...")

def intelligent_feature_selection(X, y, n_features_target=150):
    """Feature selection usando múltiples métodos y consensus"""
    
    print(f"   📊 Seleccionando {n_features_target} mejores features de {X.shape[1]}...")
    
    # Método 1: F-regression (relación lineal)
    selector_f = SelectKBest(score_func=f_regression, k=min(n_features_target, X.shape[1]))
    selector_f.fit(X, y)
    features_f = X.columns[selector_f.get_support()].tolist()
    
    # Método 2: Mutual Information (relación no lineal)
    selector_mi = SelectKBest(score_func=mutual_info_regression, k=min(n_features_target, X.shape[1]))
    selector_mi.fit(X, y)
    features_mi = X.columns[selector_mi.get_support()].tolist()
    
    # Método 3: Random Forest importance
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    rf_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    features_rf = rf_importance.head(n_features_target)['feature'].tolist()
    
    # Método 4: Correlación con target (pero no multicolinealidad)
    correlations = X.corrwith(pd.Series(y, index=X.index)).abs().sort_values(ascending=False)
    features_corr = correlations.head(n_features_target).index.tolist()
    
    # Consensus: features que aparecen en al menos 2 métodos
    all_features = features_f + features_mi + features_rf + features_corr
    feature_counts = pd.Series(all_features).value_counts()
    consensus_features = feature_counts[feature_counts >= 2].index.tolist()
    
    # Si no hay suficientes consensus, agregar los mejores por RF
    if len(consensus_features) < n_features_target:
        remaining = n_features_target - len(consensus_features)
        additional = [f for f in features_rf if f not in consensus_features][:remaining]
        consensus_features.extend(additional)
    
    # Limitar al target
    consensus_features = consensus_features[:n_features_target]
    
    print(f"   ✓ Método F-regression: {len(features_f)} features")
    print(f"   ✓ Método Mutual Info: {len(features_mi)} features")
    print(f"   ✓ Método RandomForest: {len(features_rf)} features")
    print(f"   ✓ Método Correlación: {len(features_corr)} features")
    print(f"   🎯 Consensus final: {len(consensus_features)} features")
    
    return consensus_features

# Aplicar feature selection
selected_features = intelligent_feature_selection(X_train, y_train, n_features_target=120)
X_train_selected = X_train[selected_features].copy()
X_test_selected = X_test[selected_features].copy()

print(f"✓ Features seleccionadas: {len(selected_features)}")

# ================================================================
# 🧮 PASO 3: TRANSFORMACIONES NO LINEALES INTELIGENTES
# ================================================================
print("\n🧮 PASO 3: Transformaciones no lineales inteligentes...")

def create_nonlinear_transformations(X_train, X_test, feature_list):
    """Crear transformaciones no lineales selectivas"""
    
    X_train_trans = X_train.copy()
    X_test_trans = X_test.copy()
    
    print("   📊 Analizando distribuciones para transformaciones...")
    
    # 1. Transformaciones logarítmicas para features con skew alto
    for col in feature_list[:20]:  # Solo top 20 features
        if col in X_train.columns:
            # Detectar skew
            skewness = X_train[col].skew()
            if abs(skewness) > 2 and X_train[col].min() > 0:  # Muy sesgado y positivo
                X_train_trans[f'{col}_log'] = np.log1p(X_train[col])
                X_test_trans[f'{col}_log'] = np.log1p(X_test[col])
                print(f"     ✓ Log transform: {col} (skew: {skewness:.2f})")
    
    # 2. Transformaciones de potencia para normalizar
    for col in feature_list[:15]:  # Solo top 15
        if col in X_train.columns:
            # Square root para valores positivos con cola larga
            if X_train[col].min() >= 0 and X_train[col].max() > X_train[col].mean() * 5:
                X_train_trans[f'{col}_sqrt'] = np.sqrt(X_train[col])
                X_test_trans[f'{col}_sqrt'] = np.sqrt(X_test[col])
                print(f"     ✓ Sqrt transform: {col}")
    
    # 3. Binning adaptativo basado en target para features continuas
    print("   🗂️ Creando binning adaptativo...")
    for col in feature_list[:10]:  # Solo top 10
        if col in X_train.columns and X_train[col].dtype in ['float64', 'int64']:
            try:
                # Crear bins basados en target
                binner = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
                X_train_binned = binner.fit_transform(X_train[[col]])
                X_test_binned = binner.transform(X_test[[col]])
                
                X_train_trans[f'{col}_binned'] = X_train_binned.flatten()
                X_test_trans[f'{col}_binned'] = X_test_binned.flatten()
                print(f"     ✓ Binning: {col}")
            except:
                pass
    
    print(f"   ✓ Transformaciones creadas: {X_train_trans.shape[1] - X_train.shape[1]} nuevas features")
    
    return X_train_trans, X_test_trans

# Aplicar transformaciones
X_train_trans, X_test_trans = create_nonlinear_transformations(X_train_selected, X_test_selected, selected_features)

# ================================================================
# 🔗 PASO 4: INTERACCIONES DE ALTO ORDEN SELECTIVAS
# ================================================================
print("\n🔗 PASO 4: Interacciones de alto orden selectivas...")

def create_smart_interactions(X_train, X_test, top_features, max_interactions=20):
    """Crear interacciones inteligentes entre las mejores features"""
    
    X_train_int = X_train.copy()
    X_test_int = X_test.copy()
    
    # Categorizar features por tipo
    diatom_features = [f for f in top_features if 'diatom_' in f][:5]
    chemical_features = [f for f in top_features if any(chem in f.lower() for chem in ['phosphore', 'nitrite', 'nitrate', 'ph', 'durete'])][:5]
    encoded_features = [f for f in top_features if '_encoded' in f][:3]
    geo_features = [f for f in top_features if any(geo in f for geo in ['geo_', 'Longitude', 'Latitude', 'Altitude'])][:3]
    
    print(f"   🦠 Features diatomeas: {len(diatom_features)}")
    print(f"   🧪 Features químicas: {len(chemical_features)}")
    print(f"   🎯 Features encoded: {len(encoded_features)}")
    print(f"   🌍 Features geográficas: {len(geo_features)}")
    
    interactions_created = 0
    
    # 1. Interacciones diatomeas × químicas (las más importantes biológicamente)
    for diatom in diatom_features:
        for chem in chemical_features:
            if diatom in X_train.columns and chem in X_train.columns and interactions_created < max_interactions:
                # Producto
                X_train_int[f'int_{diatom}×{chem}'] = X_train[diatom] * X_train[chem]
                X_test_int[f'int_{diatom}×{chem}'] = X_test[diatom] * X_test[chem]
                
                # Ratio (evitar división por cero)
                X_train_int[f'ratio_{diatom}÷{chem}'] = X_train[diatom] / (X_train[chem] + 1e-8)
                X_test_int[f'ratio_{diatom}÷{chem}'] = X_test[diatom] / (X_test[chem] + 1e-8)
                
                interactions_created += 2
                if interactions_created >= max_interactions:
                    break
        if interactions_created >= max_interactions:
            break
    
    # 2. Ratios entre contaminantes químicos
    for i, chem1 in enumerate(chemical_features):
        for chem2 in chemical_features[i+1:]:
            if (chem1 in X_train.columns and chem2 in X_train.columns and 
                interactions_created < max_interactions * 1.5):
                
                X_train_int[f'ratio_{chem1}÷{chem2}'] = X_train[chem1] / (X_train[chem2] + 1e-8)
                X_test_int[f'ratio_{chem1}÷{chem2}'] = X_test[chem1] / (X_test[chem2] + 1e-8)
                interactions_created += 1
    
    print(f"   ✓ Interacciones creadas: {interactions_created}")
    print(f"   📊 Total features: {X_train_int.shape[1]}")
    
    return X_train_int, X_test_int

# Aplicar interacciones inteligentes
X_train_int, X_test_int = create_smart_interactions(X_train_trans, X_test_trans, selected_features)

# ================================================================
# 📊 PASO 5: META-FEATURES AVANZADAS
# ================================================================
print("\n📊 PASO 5: Creando meta-features avanzadas...")

def create_meta_features(X_train, X_test, y_train):
    """Crear meta-features usando clustering y análisis de patrones"""
    
    X_train_meta = X_train.copy()
    X_test_meta = X_test.copy()
    
    # 1. Clustering de muestras similares
    print("   🎯 Clustering de muestras...")
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns[:50]  # Top 50 numéricas
    X_for_clustering = X_train[numeric_cols].fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_for_clustering)
    
    # K-means clustering
    kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
    clusters_train = kmeans.fit_predict(X_scaled)
    
    X_test_scaled = scaler.transform(X_test[numeric_cols].fillna(0))
    clusters_test = kmeans.predict(X_test_scaled)
    
    X_train_meta['sample_cluster'] = clusters_train
    X_test_meta['sample_cluster'] = clusters_test
    
    # Crear features de cluster
    for cluster_id in range(8):
        X_train_meta[f'is_cluster_{cluster_id}'] = (clusters_train == cluster_id).astype(int)
        X_test_meta[f'is_cluster_{cluster_id}'] = (clusters_test == cluster_id).astype(int)
    
    # 2. Distancias a centroides de clusters
    centroids = kmeans.cluster_centers_
    for i, centroid in enumerate(centroids):
        distances_train = np.linalg.norm(X_scaled - centroid, axis=1)
        distances_test = np.linalg.norm(X_test_scaled - centroid, axis=1)
        
        X_train_meta[f'dist_to_cluster_{i}'] = distances_train
        X_test_meta[f'dist_to_cluster_{i}'] = distances_test
    
    # 3. Outlier scores como features
    print("   🚨 Calculando outlier scores...")
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    outlier_scores_train = iso_forest.fit_predict(X_scaled)
    outlier_scores_test = iso_forest.predict(X_test_scaled)
    
    X_train_meta['outlier_score'] = outlier_scores_train
    X_test_meta['outlier_score'] = outlier_scores_test
    
    # 4. Distancia al promedio por HER (si existe)
    if 'HERlvl1Name_encoded' in X_train.columns:
        print("   🌍 Calculando distancias por HER...")
        her_col = 'HERlvl1Name_encoded'
        
        # Crear promedios por HER para features top
        top_numeric = numeric_cols[:20]
        her_profiles = X_train.groupby(X_train[her_col])[top_numeric].mean()
        
        # Calcular distancia de cada muestra al promedio de su HER
        distances_to_her = []
        for idx, row in X_train.iterrows():
            her_val = row[her_col]
            if her_val in her_profiles.index:
                profile = her_profiles.loc[her_val]
                sample_vals = row[top_numeric]
                distance = np.linalg.norm(sample_vals - profile)
                distances_to_her.append(distance)
            else:
                distances_to_her.append(0)
        
        X_train_meta['distance_to_her_profile'] = distances_to_her
        
        # Para test
        distances_to_her_test = []
        for idx, row in X_test.iterrows():
            her_val = row[her_col]
            if her_val in her_profiles.index:
                profile = her_profiles.loc[her_val]
                sample_vals = row[top_numeric]
                distance = np.linalg.norm(sample_vals - profile)
                distances_to_her_test.append(distance)
            else:
                distances_to_her_test.append(0)
        
        X_test_meta['distance_to_her_profile'] = distances_to_her_test
    
    print(f"   ✓ Meta-features creadas: {X_train_meta.shape[1] - X_train.shape[1]}")
    
    return X_train_meta, X_test_meta

# Aplicar meta-features
X_train_meta, X_test_meta = create_meta_features(X_train_int, X_test_int, y_train)

# ================================================================
# 🎛️ PASO 6: FEATURE SELECTION FINAL Y LIMPIEZA
# ================================================================
print("\n🎛️ PASO 6: Feature selection final y limpieza...")

def final_feature_cleanup(X_train, X_test, y_train, max_features=180):
    """Limpieza final y selección de las mejores features"""
    
    print(f"   📊 Limpiando desde {X_train.shape[1]} hacia {max_features} features...")
    
    # 1. Eliminar features con varianza muy baja
    low_variance_cols = []
    for col in X_train.columns:
        if X_train[col].var() < 1e-6:
            low_variance_cols.append(col)
    
    if low_variance_cols:
        X_train = X_train.drop(columns=low_variance_cols)
        X_test = X_test.drop(columns=low_variance_cols)
        print(f"   ✓ Eliminadas {len(low_variance_cols)} features de baja varianza")
    
    # 2. Eliminar features altamente correlacionadas
    corr_matrix = X_train.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_pairs = [(col, row) for col in upper_tri.columns for row in upper_tri.index 
                       if upper_tri.loc[row, col] > 0.95]
    
    cols_to_drop = []
    for col1, col2 in high_corr_pairs:
        # Mantener la que tenga mayor correlación con el target
        corr_col1 = abs(X_train[col1].corr(pd.Series(y_train, index=X_train.index)))
        corr_col2 = abs(X_train[col2].corr(pd.Series(y_train, index=X_train.index)))
        
        if corr_col1 < corr_col2:
            cols_to_drop.append(col1)
        else:
            cols_to_drop.append(col2)
    
    cols_to_drop = list(set(cols_to_drop))
    if cols_to_drop:
        X_train = X_train.drop(columns=cols_to_drop)
        X_test = X_test.drop(columns=cols_to_drop)
        print(f"   ✓ Eliminadas {len(cols_to_drop)} features altamente correlacionadas")
    
    # 3. Selección final por importancia
    if X_train.shape[1] > max_features:
        rf_final = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf_final.fit(X_train, y_train)
        
        importance_final = pd.DataFrame({
            'feature': X_train.columns,
            'importance': rf_final.feature_importances_
        }).sort_values('importance', ascending=False)
        
        final_features = importance_final.head(max_features)['feature'].tolist()
        X_train = X_train[final_features]
        X_test = X_test[final_features]
        
        print(f"   ✓ Seleccionadas {len(final_features)} mejores features por importancia")
    
    # 4. Rellenar NaN finales
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)
    
    print(f"   ✅ Dataset final: {X_train.shape[1]} features optimizadas")
    
    return X_train, X_test

# Aplicar limpieza final
X_train_final, X_test_final = final_feature_cleanup(X_train_meta, X_test_meta, y_train, max_features=180)

# ================================================================
# 🚀 PASO 7: VALIDACIÓN CON LIGHTGBM OPTIMIZADO
# ================================================================
print("\n🚀 PASO 7: Validación con LightGBM optimizado...")

# Parámetros optimizados para alta precisión
lgb_params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 96,  # Aumentado para mayor complejidad
    'max_depth': 8,    # Más profundo
    'learning_rate': 0.03,  # Más bajo para mejor generalización
    'feature_fraction': 0.85,
    'bagging_fraction': 0.85,
    'bagging_freq': 7,
    'min_child_samples': 15,
    'reg_alpha': 0.1,  # L1 regularization
    'reg_lambda': 0.1,  # L2 regularization
    'verbosity': -1,
    'random_state': 42
}

# Validación cruzada con GroupKFold
print("   🔄 Ejecutando validación cruzada optimizada...")
kf = GroupKFold(n_splits=5)

# Necesitamos grupos (Site_Code)
# Cargar X_train original para obtener Site_Code
X_train_original = pd.read_csv('X_train_engineered.csv')
if 'Site_Code' in X_train_original.columns:
    groups = X_train_original['Site_Code']
    splits = list(kf.split(X_train_final, y_train, groups))
    print("   ✓ Usando GroupKFold por sitios")
else:
    from sklearn.model_selection import KFold
    kf_simple = KFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(kf_simple.split(X_train_final, y_train))
    print("   ✓ Usando KFold estándar")

cv_scores = []
feature_importance_ultra = np.zeros(X_train_final.shape[1])

start_time = time.time()

for fold, (train_idx, val_idx) in enumerate(splits):
    X_fold_train = X_train_final.iloc[train_idx]
    y_fold_train = y_train.iloc[train_idx]
    X_fold_val = X_train_final.iloc[val_idx]
    y_fold_val = y_train.iloc[val_idx]
    
    # Entrenar modelo
    train_data = lgb.Dataset(X_fold_train, label=y_fold_train)
    val_data = lgb.Dataset(X_fold_val, label=y_fold_val, reference=train_data)
    
    model = lgb.train(
        lgb_params,
        train_data,
        num_boost_round=500,  # Más iteraciones
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    # Predecir
    y_pred = model.predict(X_fold_val)
    
    # Métricas
    mse = mean_squared_error(y_fold_val, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_fold_val, y_pred)
    r2 = r2_score(y_fold_val, y_pred)
    
    cv_scores.append({
        'fold': fold + 1,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    })
    
    # Acumular importancia
    feature_importance_ultra += model.feature_importance(importance_type='gain')
    
    print(f"     Fold {fold+1}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")

training_time = time.time() - start_time

# Estadísticas finales
cv_df = pd.DataFrame(cv_scores)
mean_scores = cv_df.mean()
std_scores = cv_df.std()

print(f"\n📊 RESULTADOS ULTRA-AVANZADOS ({training_time:.1f}s):")
print(f"   🎯 R² = {mean_scores['r2']:.4f} ± {std_scores['r2']:.4f}")
print(f"   📏 RMSE = {mean_scores['rmse']:.4f} ± {std_scores['rmse']:.4f}")
print(f"   📐 MAE = {mean_scores['mae']:.4f} ± {std_scores['mae']:.4f}")

# Calcular mejora
precision_percent = mean_scores['r2'] * 100
baseline_precision = 80.3  # Precisión anterior

print(f"\n🎯 ANÁLISIS DE MEJORA:")
print(f"   📈 Precisión anterior: {baseline_precision:.1f}%")
print(f"   🚀 Precisión nueva: {precision_percent:.1f}%")
print(f"   ⬆️ Mejora: +{precision_percent - baseline_precision:.1f} puntos")

if precision_percent >= 90:
    print("   🏆 ¡OBJETIVO 90% CUMPLIDO!")
elif precision_percent >= 85:
    print("   🥈 Excelente! Muy cerca del objetivo")
elif precision_percent > baseline_precision:
    print("   📈 Mejora positiva, continuar optimizando")
else:
    print("   ⚠️ Sin mejora, revisar técnicas")

# Top features más importantes
feature_importance_norm = feature_importance_ultra / feature_importance_ultra.sum()
feature_importance_df = pd.DataFrame({
    'feature': X_train_final.columns,
    'importance': feature_importance_norm
}).sort_values('importance', ascending=False)

print(f"\n🔝 TOP 10 FEATURES ULTRA-OPTIMIZADAS:")
for i, (_, row) in enumerate(feature_importance_df.head(10).iterrows()):
    print(f"   {i+1:2d}. {row['feature']:<35} ({row['importance']:.4f})")

# ================================================================
# 💾 PASO 8: GUARDAR DATASETS ULTRA-OPTIMIZADOS
# ================================================================
print("\n💾 PASO 8: Guardando datasets ultra-optimizados...")

# Guardar datasets finales
X_train_final.to_csv('X_train_ultra.csv', index=False)
X_test_final.to_csv('X_test_ultra.csv', index=False)
y_train.to_csv('y_train_ultra.csv', index=False)

# Dataset unificado
train_ultra = X_train_final.copy()
train_ultra['IBD'] = y_train
train_ultra.to_csv('train_ultra_complete.csv', index=False)

# Guardar resultados
cv_df.to_csv('validation_results_ultra.csv', index=False)
feature_importance_df.to_csv('feature_importance_ultra.csv', index=False)

print(f"✓ X_train_ultra.csv: {X_train_final.shape[0]:,} × {X_train_final.shape[1]}")
print(f"✓ X_test_ultra.csv: {X_test_final.shape[0]:,} × {X_test_final.shape[1]}")
print(f"✓ validation_results_ultra.csv: Métricas detalladas")
print(f"✓ feature_importance_ultra.csv: Ranking optimizado")

# ================================================================
# 🎯 RESUMEN EJECUTIVO ULTRA-AVANZADO
# ================================================================
print("\n" + "="*70)
print("🎯 RESUMEN EJECUTIVO - FEATURE ENGINEERING ULTRA-AVANZADO")
print("="*70)

print(f"\n📊 TRANSFORMACIÓN COMPLETADA:")
print(f"   • Features iniciales: {X_train.shape[1]} → {X_train_final.shape[1]} ultra-optimizadas")
print(f"   • Técnicas aplicadas: 6 métodos avanzados")
print(f"   • Tiempo procesamiento: {training_time:.1f}s")

print(f"\n🛠️ TÉCNICAS IMPLEMENTADAS:")
print(f"   • 🔍 Feature Selection multi-método (F-test, MI, RF, Correlación)")
print(f"   • 🧮 Transformaciones no lineales (log, sqrt, binning)")
print(f"   • 🔗 Interacciones inteligentes (diatomeas×químicas)")
print(f"   • 📊 Meta-features (clustering, outliers, distancias)")
print(f"   • 🎛️ Limpieza avanzada (correlación, varianza)")

print(f"\n📈 RENDIMIENTO ALCANZADO:")
print(f"   • 🎯 R² Score: {mean_scores['r2']:.4f} ± {std_scores['r2']:.4f}")
print(f"   • 📊 Precisión: {precision_percent:.1f}%")
print(f"   • ⬆️ Mejora vs baseline: +{precision_percent - baseline_precision:.1f} puntos")

objetivo_status = "✅ CUMPLIDO" if precision_percent >= 90 else "📈 En progreso"
print(f"   • 🎯 Objetivo 90%: {objetivo_status}")

print(f"\n🔝 INSIGHTS CLAVE:")
top_3_features = feature_importance_df.head(3)
for i, (_, row) in enumerate(top_3_features.iterrows()):
    feature_type = "🦠" if "diatom" in row['feature'] else "🧪" if any(chem in row['feature'].lower() for chem in ['phosphore', 'nitrite']) else "🎯"
    print(f"   {i+1}. {feature_type} {row['feature']}: {row['importance']:.1%}")

if precision_percent >= 90:
    print(f"\n🏆 ¡FELICITACIONES! OBJETIVO 90% ALCANZADO")
    print(f"   • Pipeline ultra-optimizado exitoso")
    print(f"   • Listo para producción")
elif precision_percent >= 85:
    print(f"\n🚀 EXCELENTE PROGRESO - MUY CERCA DEL OBJETIVO")
    print(f"   • Siguiente paso: Hyperparameter tuning intensivo")
    print(f"   • O ensemble de múltiples modelos")
else:
    print(f"\n📈 MEJORA POSITIVA - CONTINUAR OPTIMIZACIÓN")
    print(f"   • Próximo paso: Ensemble avanzado")
    print(f"   • Considerar más transformaciones")

print(f"\n" + "="*70)