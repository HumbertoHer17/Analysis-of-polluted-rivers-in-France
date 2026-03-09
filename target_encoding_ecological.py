#!/usr/bin/env python3
"""
🌊 TARGET ENCODING ECOLÓGICO - BREAKTHROUGH STRATEGY
==================================================
Estrategia específica para romper plateau del 83.39%

COLUMNAS ECOLÓGICAS IDENTIFICADAS:
- HERlvl1Name_encoded: Región hidrográfica nivel 1
- HERlvl2Name_encoded: Región hidrográfica nivel 2  
- Watershed_encoded: Cuenca específica

1. 🌊 Target encoding OOF por cuenca hidrográfica
2. 🗺️ Estadísticas locales del IBD por región
3. 📊 Features de contexto ecológico jerárquico
4. 🦠 Meta-features de diversidad por cuenca
5. 🔬 Interacciones cuenca-calidad del agua

Objetivo: 83.39% → 87-90%+
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import VotingRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
import warnings
import time
warnings.filterwarnings('ignore')

print("🌊 TARGET ENCODING ECOLÓGICO - BREAKTHROUGH STRATEGY")
print("="*60)

# ================================================================
# 📊 PASO 1: CARGAR DATOS Y ANÁLISIS ECOLÓGICO
# ================================================================
print("\n📊 PASO 1: Cargando datos y analizando estructura ecológica...")

X_train = pd.read_csv('X_train_ultra.csv')
y_train = pd.read_csv('y_train_ultra.csv').squeeze()
X_test = pd.read_csv('X_test_ultra.csv')

print(f"✓ Datos cargados: {X_train.shape[0]:,} × {X_train.shape[1]} features")
print(f"✓ IBD range: {y_train.min():.3f} - {y_train.max():.3f}")
print(f"✓ IBD mean ± std: {y_train.mean():.3f} ± {y_train.std():.3f}")

# Columnas ecológicas identificadas
ecological_cols = ['HERlvl1Name_encoded', 'HERlvl2Name_encoded', 'Watershed_encoded']

print(f"\n🗺️ Analizando estructura ecológica:")
for col in ecological_cols:
    if col in X_train.columns:
        n_unique = X_train[col].nunique()
        print(f"   {col}: {n_unique} categorías únicas")
    else:
        print(f"   ⚠️ {col}: No encontrada")
        ecological_cols.remove(col)

print(f"✓ Columnas ecológicas válidas: {len(ecological_cols)}")

# ================================================================
# 🌊 PASO 2: TARGET ENCODING ROBUSTO CON OOF
# ================================================================
print("\n🌊 PASO 2: Target encoding robusto con validación cruzada...")

def robust_target_encoding_oof(X_train, y_train, X_test, categorical_cols, cv_folds=5):
    """
    Target encoding robusto usando Out-of-Fold para evitar overfitting
    """
    
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    encoded_features = {}
    
    # Estadísticas globales como fallback
    global_mean = y_train.mean()
    global_std = y_train.std()
    global_min = y_train.min()
    global_max = y_train.max()
    
    for col in categorical_cols:
        print(f"   🎯 Procesando {col}...")
        
        # Asegurar que sea categórica
        X_train[col] = X_train[col].astype(int)
        X_test[col] = X_test[col].astype(int)
        
        # Arrays para guardar encodings OOF
        oof_mean = np.full(len(X_train), global_mean)
        oof_std = np.full(len(X_train), global_std)
        oof_count = np.full(len(X_train), 1.0)
        oof_min = np.full(len(X_train), global_min)
        oof_max = np.full(len(X_train), global_max)
        
        # Encoding OOF para entrenamiento
        for train_idx, val_idx in kf.split(X_train):
            # Calcular estadísticas en fold de entrenamiento
            train_data = X_train.iloc[train_idx]
            train_targets = y_train.iloc[train_idx]
            
            # Agrupar por categoría y calcular estadísticas
            stats_dict = {}
            for category in train_data[col].unique():
                mask = train_data[col] == category
                if mask.sum() > 0:
                    cat_targets = train_targets[mask]
                    stats_dict[category] = {
                        'mean': cat_targets.mean(),
                        'std': cat_targets.std() if len(cat_targets) > 1 else global_std,
                        'count': len(cat_targets),
                        'min': cat_targets.min(),
                        'max': cat_targets.max()
                    }
            
            # Aplicar encoding a fold de validación
            val_data = X_train.iloc[val_idx]
            for idx_pos, idx in enumerate(val_idx):
                category = val_data.iloc[idx_pos][col]
                if category in stats_dict:
                    oof_mean[idx] = stats_dict[category]['mean']
                    oof_std[idx] = stats_dict[category]['std']
                    oof_count[idx] = stats_dict[category]['count']
                    oof_min[idx] = stats_dict[category]['min']
                    oof_max[idx] = stats_dict[category]['max']
                # Si no está en stats_dict, usar valores globales (ya inicializados)
        
        # Encoding para test (usando todo el conjunto de entrenamiento)
        print(f"     🔄 Calculando estadísticas completas para test...")
        full_stats = {}
        for category in X_train[col].unique():
            mask = X_train[col] == category
            if mask.sum() > 0:
                cat_targets = y_train[mask]
                full_stats[category] = {
                    'mean': cat_targets.mean(),
                    'std': cat_targets.std() if len(cat_targets) > 1 else global_std,
                    'count': len(cat_targets),
                    'min': cat_targets.min(),
                    'max': cat_targets.max()
                }
        
        # Aplicar a test
        test_mean = np.full(len(X_test), global_mean)
        test_std = np.full(len(X_test), global_std)
        test_count = np.full(len(X_test), 1.0)
        test_min = np.full(len(X_test), global_min)
        test_max = np.full(len(X_test), global_max)
        
        for i, category in enumerate(X_test[col]):
            if category in full_stats:
                test_mean[i] = full_stats[category]['mean']
                test_std[i] = full_stats[category]['std']
                test_count[i] = full_stats[category]['count']
                test_min[i] = full_stats[category]['min']
                test_max[i] = full_stats[category]['max']
        
        # Guardar features básicas
        encoded_features[f'{col}_target_mean'] = (oof_mean.copy(), test_mean.copy())
        encoded_features[f'{col}_target_std'] = (oof_std.copy(), test_std.copy())
        encoded_features[f'{col}_target_count'] = (oof_count.copy(), test_count.copy())
        encoded_features[f'{col}_target_min'] = (oof_min.copy(), test_min.copy())
        encoded_features[f'{col}_target_max'] = (oof_max.copy(), test_max.copy())
        
        # Features derivadas avanzadas
        # 1. Rango IBD por cuenca
        oof_range = oof_max - oof_min
        test_range = test_max - test_min
        encoded_features[f'{col}_target_range'] = (oof_range, test_range)
        
        # 2. Coefficient of variation (variabilidad relativa)
        oof_cv = np.where(np.abs(oof_mean) > 0.001, oof_std / np.abs(oof_mean), 0)
        test_cv = np.where(np.abs(test_mean) > 0.001, test_std / np.abs(test_mean), 0)
        encoded_features[f'{col}_target_cv'] = (oof_cv, test_cv)
        
        # 3. Desviación de la media global (qué tan diferente es esta cuenca)
        oof_deviation = np.abs(oof_mean - global_mean)
        test_deviation = np.abs(test_mean - global_mean)
        encoded_features[f'{col}_target_deviation'] = (oof_deviation, test_deviation)
        
        # 4. Percentil de calidad (dónde está esta cuenca en el ranking)
        cuenca_means = [stats['mean'] for stats in full_stats.values()]
        if len(cuenca_means) > 1:
            cuenca_means_sorted = sorted(cuenca_means)
            oof_percentile = np.zeros_like(oof_mean)
            test_percentile = np.zeros_like(test_mean)
            
            for i in range(len(oof_mean)):
                mean_val = oof_mean[i]
                percentile = np.searchsorted(cuenca_means_sorted, mean_val) / len(cuenca_means_sorted)
                oof_percentile[i] = percentile
            
            for i in range(len(test_mean)):
                mean_val = test_mean[i]
                percentile = np.searchsorted(cuenca_means_sorted, mean_val) / len(cuenca_means_sorted)
                test_percentile[i] = percentile
            
            encoded_features[f'{col}_target_percentile'] = (oof_percentile, test_percentile)
        
        # 5. Logaritmo del count (tamaño de muestra log-transformado)
        oof_log_count = np.log1p(oof_count)
        test_log_count = np.log1p(test_count)
        encoded_features[f'{col}_log_count'] = (oof_log_count, test_log_count)
        
        print(f"     ✓ {col}: {len(X_train[col].unique())} categorías → {len([k for k in encoded_features.keys() if col in k])} features")
    
    return encoded_features

# Aplicar target encoding
if len(ecological_cols) > 0:
    print(f"   🎯 Aplicando target encoding a {len(ecological_cols)} columnas...")
    
    start_time = time.time()
    encoded_features = robust_target_encoding_oof(
        X_train, y_train, X_test, ecological_cols, cv_folds=5
    )
    encoding_time = time.time() - start_time
    
    # Agregar features al dataset
    features_added = 0
    for feature_name, (train_values, test_values) in encoded_features.items():
        X_train[feature_name] = train_values
        X_test[feature_name] = test_values
        features_added += 1
    
    print(f"     ✓ {features_added} features de target encoding agregadas")
    print(f"     ✓ Tiempo de encoding: {encoding_time:.1f}s")
    
else:
    print("   ⚠️ No se encontraron columnas ecológicas válidas")
    exit(1)

# ================================================================
# 🔬 PASO 3: FEATURES DE INTERACCIÓN CUENCA-CALIDAD
# ================================================================
print("\n🔬 PASO 3: Features de interacción cuenca-calidad del agua...")

# Buscar features de calidad del agua
water_quality_features = []
for col in X_train.columns:
    if any(keyword in col.lower() for keyword in 
           ['phosphore', 'nitrate', 'nitrite', 'oxygen', 'ph', 'conductivity', 
            'turbidity', 'durete', 'zinc', 'nickel', 'plomb']):
        water_quality_features.append(col)

print(f"   💧 Features de calidad del agua identificadas: {len(water_quality_features)}")

# Crear interacciones inteligentes
interaction_features = 0
if len(water_quality_features) >= 3:
    # Solo usar las primeras 5 para evitar explosión combinatoria
    top_water_features = water_quality_features[:5]
    
    for water_feat in top_water_features:
        for eco_col in ecological_cols:
            if f'{eco_col}_target_mean' in X_train.columns:
                # Interacción: (valor químico) * (IBD promedio de la cuenca)
                interaction_name = f'interaction_{water_feat}_x_{eco_col}_mean'
                X_train[interaction_name] = X_train[water_feat] * X_train[f'{eco_col}_target_mean']
                X_test[interaction_name] = X_test[water_feat] * X_test[f'{eco_col}_target_mean']
                interaction_features += 1
                
                # Ratio: (valor químico) / (IBD promedio de la cuenca)
                ratio_name = f'ratio_{water_feat}_div_{eco_col}_mean'
                X_train[ratio_name] = X_train[water_feat] / (X_train[f'{eco_col}_target_mean'] + 1e-8)
                X_test[ratio_name] = X_test[water_feat] / (X_test[f'{eco_col}_target_mean'] + 1e-8)
                interaction_features += 1

print(f"     ✓ {interaction_features} features de interacción creadas")

print(f"✓ Dataset final: {X_train.shape[1]} features (+{features_added + interaction_features} nuevas)")

# ================================================================
# 🎯 PASO 4: VALIDACIÓN CON MODELOS OPTIMIZADOS
# ================================================================
print("\n🎯 PASO 4: Validación con modelos optimizados...")

# Configuración basada en tus mejores resultados anteriores
lgb_model = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    num_leaves=80,
    max_depth=7,
    learning_rate=0.05,
    n_estimators=300,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    verbosity=-1,
    random_state=42,
    n_jobs=1
)

xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    max_depth=6,
    learning_rate=0.07,
    n_estimators=300,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbosity=0,
    n_jobs=1
)

# Validación cruzada con 5 folds
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("   📊 Validando modelos con target encoding ecológico...")

models = {
    'LightGBM_EcoEncoded': lgb_model,
    'XGBoost_EcoEncoded': xgb_model
}

individual_scores = {}
individual_times = {}

for name, model in models.items():
    print(f"     🔄 {name}...")
    start_time = time.time()
    scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2', n_jobs=1)
    elapsed = time.time() - start_time
    
    individual_scores[name] = scores.mean()
    individual_times[name] = elapsed
    
    print(f"       R² = {scores.mean():.4f} ± {scores.std():.4f} ({elapsed:.1f}s)")

# Ensemble voting
print(f"     🎭 Ensemble Voting...")
voting_model = VotingRegressor([
    ('lgb', lgb_model),
    ('xgb', xgb_model)
], n_jobs=1)

start_time = time.time()
voting_scores = cross_val_score(voting_model, X_train, y_train, cv=kf, scoring='r2', n_jobs=1)
voting_time = time.time() - start_time
ensemble_r2 = voting_scores.mean()

print(f"       R² = {ensemble_r2:.4f} ± {voting_scores.std():.4f} ({voting_time:.1f}s)")

# ================================================================
# 🏆 PASO 5: ANÁLISIS DE RESULTADOS
# ================================================================
print("\n🏆 PASO 5: Análisis de breakthrough...")

# Encontrar el mejor modelo
all_scores = {
    **individual_scores,
    'Ensemble_EcoEncoded': ensemble_r2
}

best_model_name = max(all_scores.keys(), key=lambda k: all_scores[k])
best_r2 = all_scores[best_model_name]
final_precision = best_r2 * 100

# Comparación con resultado anterior
baseline_precision = 83.39
mejora_vs_baseline = final_precision - baseline_precision

print(f"\n📊 COMPARACIÓN DE RESULTADOS:")
print(f"   📈 Baseline (sin target encoding): {baseline_precision:.2f}%")
print(f"   🌊 Con Target Encoding Ecológico: {final_precision:.2f}%")
print(f"   ⬆️ Mejora obtenida: {mejora_vs_baseline:+.2f} puntos")

# Análisis de breakthrough
if mejora_vs_baseline >= 3.0:
    print(f"\n🏆 ¡BREAKTHROUGH CONFIRMADO!")
    print(f"   🚀 Target encoding ecológico ES MUY EFECTIVO")
    print(f"   🎯 Objetivo 90% más cerca: faltan {90 - final_precision:.1f} puntos")
elif mejora_vs_baseline >= 1.5:
    print(f"\n🥈 ¡MEJORA SIGNIFICATIVA!")
    print(f"   📈 Estrategia prometedora y confiable")
    print(f"   🔧 Continuar refinando para llegar a 90%")
elif mejora_vs_baseline >= 0.5:
    print(f"\n🥉 Mejora positiva pero modesta")
    print(f"   📊 Target encoding funciona, necesita complementarse")
elif mejora_vs_baseline > 0:
    print(f"\n📈 Mejora leve")
    print(f"   🎯 Probar refinamientos y combinaciones")
else:
    print(f"\n⚠️ Sin mejora o regresión")
    print(f"   🔄 Revisar implementación o probar otra estrategia")

# Detalles por modelo
print(f"\n📋 DETALLE POR MODELO:")
for model_name, score in sorted(all_scores.items(), key=lambda x: x[1], reverse=True):
    precision = score * 100
    improvement = precision - baseline_precision
    print(f"   {model_name}: {precision:.2f}% ({improvement:+.2f})")

# ================================================================
# 💾 PASO 6: ENTRENAR MODELO FINAL Y GUARDAR
# ================================================================
print(f"\n💾 PASO 6: Entrenando modelo final y guardando resultados...")

# Entrenar el mejor modelo
if best_model_name == 'Ensemble_EcoEncoded':
    print(f"   🎭 Entrenando Ensemble como modelo final...")
    final_model = voting_model
elif best_model_name == 'LightGBM_EcoEncoded':
    print(f"   🌟 Entrenando LightGBM como modelo final...")
    final_model = lgb_model
else:
    print(f"   🌟 Entrenando XGBoost como modelo final...")
    final_model = xgb_model

# Entrenar en datos completos
final_model.fit(X_train, y_train)

# Generar predicciones
train_predictions = final_model.predict(X_train)
test_predictions = final_model.predict(X_test)

# Métricas en entrenamiento (solo para referencia)
train_r2 = r2_score(y_train, train_predictions)
train_rmse = np.sqrt(mean_squared_error(y_train, train_predictions))
train_mae = mean_absolute_error(y_train, train_predictions)

print(f"   📊 Métricas en entrenamiento (referencia):")
print(f"     R² = {train_r2:.4f}")
print(f"     RMSE = {train_rmse:.4f}")
print(f"     MAE = {train_mae:.4f}")

# Guardar predicciones
test_results = pd.DataFrame({
    'prediction': test_predictions
})
test_results.to_csv('test_predictions_target_encoding_eco.csv', index=False)

# Guardar resumen detallado
eco_encoding_summary = {
    'strategy': 'Target_Encoding_Ecological',
    'best_model': best_model_name,
    'best_r2_cv': best_r2,
    'final_precision': final_precision,
    'improvement_vs_baseline': mejora_vs_baseline,
    'ecological_cols_used': len(ecological_cols),
    'target_encoded_features': features_added,
    'interaction_features': interaction_features,
    'total_features_final': X_train.shape[1],
    'encoding_time_sec': encoding_time,
    'lgb_score': individual_scores.get('LightGBM_EcoEncoded', 0),
    'xgb_score': individual_scores.get('XGBoost_EcoEncoded', 0),
    'ensemble_score': ensemble_r2,
    'train_r2_reference': train_r2
}

summary_df = pd.DataFrame([eco_encoding_summary])
summary_df.to_csv('target_encoding_ecological_summary.csv', index=False)

print(f"\n✅ ARCHIVOS GENERADOS:")
print(f"   📄 test_predictions_target_encoding_eco.csv: Predicciones finales")
print(f"   📊 target_encoding_ecological_summary.csv: Resumen completo")

# ================================================================
# 🎯 RESUMEN EJECUTIVO
# ================================================================
print(f"\n" + "="*65)
print(f"🌊 RESUMEN EJECUTIVO - TARGET ENCODING ECOLÓGICO")
print(f"="*65)

print(f"\n📊 CONFIGURACIÓN:")
print(f"   🗺️ Columnas ecológicas: {', '.join(ecological_cols)}")
print(f"   🎯 Features de target encoding: {features_added}")
print(f"   🔗 Features de interacción: {interaction_features}")
print(f"   📈 Features totales: {X_train.shape[1]}")

print(f"\n🏆 RESULTADOS:")
print(f"   🎭 Mejor modelo: {best_model_name}")
print(f"   📊 R² (CV): {best_r2:.4f}")
print(f"   🎯 Precisión: {final_precision:.2f}%")
print(f"   ⬆️ Mejora: {mejora_vs_baseline:+.2f} puntos")

if mejora_vs_baseline >= 1.5:
    print(f"\n🎉 ¡ESTRATEGIA EXITOSA!")
    print(f"   ✅ Target encoding ecológico FUNCIONA")
    print(f"   🚀 Recomendación: Refinar y optimizar más")
elif mejora_vs_baseline > 0:
    print(f"\n📈 Progreso positivo")
    print(f"   ⚙️ Recomendación: Combinar con otras técnicas")
else:
    print(f"\n🔄 Necesita ajustes")
    print(f"   🎯 Recomendación: Probar estrategia ultra-avanzada")

print(f"\n⏱️ TIEMPO TOTAL: ~{encoding_time + sum(individual_times.values()) + voting_time:.0f}s")
print(f"✅ TARGET ENCODING ECOLÓGICO COMPLETADO")
print(f"="*65)