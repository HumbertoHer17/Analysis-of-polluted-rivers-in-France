#!/usr/bin/env python3
"""
🚀 ENSEMBLE ULTRA-OPTIMIZADO - VERSIÓN RÁPIDA
============================================
Optimizado para datasets grandes - Evita cuelgues en GridSearchCV

Estrategias:
1. Hyperparameter tuning más eficiente
2. Feature selection inteligente 
3. Ensemble selectivo optimizado
4. Validación rápida pero robusta

Objetivo: 83.4% → 87%+ en tiempo razonable
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression
import lightgbm as lgb
import xgboost as xgb
import warnings
import time
warnings.filterwarnings('ignore')

print("🚀 ENSEMBLE ULTRA-OPTIMIZADO - VERSIÓN RÁPIDA")
print("="*60)

# ================================================================
# 📊 PASO 1: CARGAR Y OPTIMIZAR DATOS
# ================================================================
print("\n📊 PASO 1: Cargando y optimizando datos...")

X_train = pd.read_csv('X_train_ultra.csv')
y_train = pd.read_csv('y_train_ultra.csv').squeeze()
X_test = pd.read_csv('X_test_ultra.csv')

print(f"✓ X_train: {X_train.shape[0]:,} × {X_train.shape[1]} features")

# OPTIMIZACIÓN 1: Feature Selection MÁS AGRESIVA
print("   🧹 Aplicando feature selection inteligente...")
selector = SelectKBest(score_func=mutual_info_regression, k=min(120, X_train.shape[1]))
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

selected_features = X_train.columns[selector.get_support()]
X_train = pd.DataFrame(X_train_selected, columns=selected_features)
X_test = pd.DataFrame(X_test_selected, columns=selected_features)

print(f"✓ Features optimizadas: {X_train.shape[1]} seleccionadas")

# OPTIMIZACIÓN 2: Feature Engineering SELECTIVO
print("   🧬 Creando features de interacción selectivas...")
top_features = []

# Buscar features conocidas importantes
important_candidates = ['Phosphore_total', 'Orthophosphates_PO4', 'Nitrites', 
                       'diatom_achnanthes_abundance', 'Durete_totale']

for feat in important_candidates:
    if feat in X_train.columns:
        top_features.append(feat)

print(f"   📊 Features importantes encontradas: {top_features}")

# Solo crear ratios entre las 3 mejores para no explotar el dataset
if len(top_features) >= 2:
    feat1, feat2 = top_features[0], top_features[1]
    # Ratio principal
    ratio_name = f'ratio_{feat1}_div_{feat2}'
    X_train[ratio_name] = X_train[feat1] / (X_train[feat2] + 1e-8)
    X_test[ratio_name] = X_test[feat1] / (X_test[feat2] + 1e-8)
    
    if len(top_features) >= 3:
        feat3 = top_features[2]
        # Segundo ratio
        ratio_name2 = f'ratio_{feat1}_div_{feat3}'
        X_train[ratio_name2] = X_train[feat1] / (X_train[feat3] + 1e-8)
        X_test[ratio_name2] = X_test[feat1] / (X_test[feat3] + 1e-8)

print(f"✓ Features expandidas: {X_train.shape[1]} total")

# ================================================================
# 🎯 PASO 2: HYPERPARAMETER TUNING EFICIENTE
# ================================================================
print("\n🎯 PASO 2: Hyperparameter tuning eficiente...")

# En lugar de GridSearch exhaustivo, usar RandomizedSearch MÁS RÁPIDO
print("   🔧 Optimizando LightGBM (RandomizedSearch)...")

lgb_param_distributions = {
    'num_leaves': [60, 80, 100],
    'max_depth': [6, 7, 8],
    'learning_rate': [0.03, 0.05, 0.07],
    'n_estimators': [200, 300],
    'reg_alpha': [0.05, 0.1],
    'reg_lambda': [0.05, 0.1]
}

lgb_base = lgb.LGBMRegressor(
    objective='regression',
    metric='rmse',
    boosting_type='gbdt',
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=5,
    min_child_samples=20,
    verbosity=-1,
    random_state=42,
    n_jobs=1
)

# RandomizedSearch es MUCHO más rápido que GridSearch
lgb_random = RandomizedSearchCV(
    lgb_base, lgb_param_distributions, 
    n_iter=10,  # Solo 10 iteraciones en lugar de todas las combinaciones
    cv=3, scoring='r2', n_jobs=1, verbose=0, random_state=42
)

start_time = time.time()
lgb_random.fit(X_train, y_train)
lgb_time = time.time() - start_time

lgb_optimized = lgb_random.best_estimator_
print(f"     ✓ Mejor R² LGB: {lgb_random.best_score_:.4f} ({lgb_time:.1f}s)")

# XGBoost también con RandomizedSearch
print("   🔧 Optimizando XGBoost (RandomizedSearch)...")

xgb_param_distributions = {
    'max_depth': [5, 6, 7],
    'learning_rate': [0.05, 0.07, 0.1],
    'n_estimators': [200, 300],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9],
    'reg_alpha': [0.05, 0.1],
    'reg_lambda': [0.05, 0.1]
}

xgb_base = xgb.XGBRegressor(
    objective='reg:squarederror',
    min_child_weight=10,
    random_state=42,
    n_jobs=1,
    verbosity=0
)

xgb_random = RandomizedSearchCV(
    xgb_base, xgb_param_distributions,
    n_iter=10,  # Solo 10 iteraciones
    cv=3, scoring='r2', n_jobs=1, verbose=0, random_state=42
)

start_time = time.time()
xgb_random.fit(X_train, y_train)
xgb_time = time.time() - start_time

xgb_optimized = xgb_random.best_estimator_
print(f"     ✓ Mejor R² XGB: {xgb_random.best_score_:.4f} ({xgb_time:.1f}s)")

# ================================================================
# 🎭 PASO 3: ENSEMBLE SELECTIVO Y RÁPIDO
# ================================================================
print("\n🎭 PASO 3: Ensemble selectivo optimizado...")

# Validación con menos folds para velocidad
kf = KFold(n_splits=3, shuffle=True, random_state=42)  # 3 en lugar de 5

models_optimized = {
    'XGBoost_Optimized': xgb_optimized,
    'LightGBM_Optimized': lgb_optimized
}

print("   📊 Validando modelos optimizados:")
individual_scores = {}

for name, model in models_optimized.items():
    start_time = time.time()
    scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2', n_jobs=1)
    elapsed = time.time() - start_time
    individual_scores[name] = scores.mean()
    print(f"     {name}: R² = {scores.mean():.4f} ± {scores.std():.4f} ({elapsed:.1f}s)")

# Ensemble SOLO con los 2 mejores (ya son solo 2)
voting_optimized = VotingRegressor([
    ('xgb_opt', xgb_optimized),
    ('lgb_opt', lgb_optimized)
], n_jobs=1)

print("\n   🔄 Validando Ensemble Optimizado...")
start_time = time.time()
voting_scores = cross_val_score(voting_optimized, X_train, y_train, cv=kf, scoring='r2', n_jobs=1)
voting_time = time.time() - start_time
voting_r2 = voting_scores.mean()
voting_std = voting_scores.std()

print(f"     R² = {voting_r2:.4f} ± {voting_std:.4f} ({voting_time:.1f}s)")

# ================================================================
# 🔗 PASO 4: BLENDING RÁPIDO (SIN STACKING COMPLEJO)
# ================================================================
print("\n🔗 PASO 4: Blending rápido...")

def simple_blending(models, X_train, y_train, X_test, cv_folds=3):
    """Blending simple pero efectivo"""
    
    kf_blend = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    oof_preds = np.zeros((X_train.shape[0], len(models)))
    test_preds = np.zeros((X_test.shape[0], len(models)))
    
    for i, (name, model) in enumerate(models.items()):
        print(f"     🔄 Procesando {name}...")
        
        oof_model_preds = np.zeros(X_train.shape[0])
        test_model_preds = np.zeros(X_test.shape[0])
        
        for train_idx, val_idx in kf_blend.split(X_train):
            model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            oof_model_preds[val_idx] = model.predict(X_train.iloc[val_idx])
            test_model_preds += model.predict(X_test) / cv_folds
        
        oof_preds[:, i] = oof_model_preds
        test_preds[:, i] = test_model_preds
        
        r2_oof = r2_score(y_train, oof_model_preds)
        print(f"       R² OOF: {r2_oof:.4f}")
    
    return oof_preds, test_preds

print("   🎯 Blending con 2 modelos...")
oof_predictions, test_predictions = simple_blending(models_optimized, X_train, y_train, X_test)

# Meta-learner simple
print("\n🎯 PASO 5: Meta-learner simple...")
meta_learner = Ridge(alpha=0.1, random_state=42)
meta_scores = cross_val_score(meta_learner, oof_predictions, y_train, cv=kf, scoring='r2', n_jobs=1)
meta_r2 = meta_scores.mean()

print(f"   📊 Blending con meta-learner:")
print(f"     R² = {meta_r2:.4f} ± {meta_scores.std():.4f}")

# Entrenar meta-learner final
meta_learner.fit(oof_predictions, y_train)
test_blend_predictions = meta_learner.predict(test_predictions)

# ================================================================
# 🏆 PASO 6: COMPARACIÓN FINAL
# ================================================================
print("\n🏆 PASO 6: Comparación final...")

# Comparar métodos
methods_comparison = {
    'XGBoost_Individual': individual_scores['XGBoost_Optimized'],
    'LightGBM_Individual': individual_scores['LightGBM_Optimized'],
    'Ensemble_Voting': voting_r2,
    'Blending_Meta': meta_r2
}

print(f"\n📊 COMPARACIÓN DE MÉTODOS:")
for method, score in sorted(methods_comparison.items(), key=lambda x: x[1], reverse=True):
    print(f"   {method}: R² = {score:.4f} ({score*100:.1f}%)")

# Seleccionar el mejor método
best_method, best_r2 = max(methods_comparison.items(), key=lambda x: x[1])
final_precision = best_r2 * 100

print(f"\n🏆 MEJOR MÉTODO: {best_method}")
print(f"   📊 R² = {best_r2:.4f}")
print(f"   📈 Precisión: {final_precision:.1f}%")

# Generar predicciones finales según el mejor método
if best_method == 'Blending_Meta':
    final_test_predictions = test_blend_predictions
else:
    # Entrenar el mejor modelo individual o ensemble
    if best_method == 'Ensemble_Voting':
        voting_optimized.fit(X_train, y_train)
        final_test_predictions = voting_optimized.predict(X_test)
    elif best_method == 'XGBoost_Individual':
        xgb_optimized.fit(X_train, y_train)
        final_test_predictions = xgb_optimized.predict(X_test)
    else:  # LightGBM_Individual
        lgb_optimized.fit(X_train, y_train)
        final_test_predictions = lgb_optimized.predict(X_test)

# ================================================================
# 📈 PASO 7: ANÁLISIS DE MEJORA
# ================================================================
print("\n📈 PASO 7: Análisis de mejora...")

mejora_vs_anterior = final_precision - 83.4

print(f"\n🎯 EVOLUCIÓN DE PRECISIÓN:")
print(f"   📈 Feature Engineering básico: 62.4%")
print(f"   🦠 Con features de diatomeas: 80.3%")
print(f"   🚀 Ultra Feature Engineering: 84.0%")
print(f"   🎭 Ensemble anterior: 83.4%")
print(f"   🏆 Ensemble Ultra-Optimizado: {final_precision:.1f}%")

print(f"\n📊 MEJORAS:")
print(f"   ⬆️ Mejora vs anterior: {mejora_vs_anterior:+.1f} puntos")

if final_precision >= 87:
    print("\n🏆 ¡EXCELENTE PROGRESO!")
    print("   🚀 ESTRATEGIAS FINALES PARA 90%:")
    print("   1. 🎯 Bayesian optimization con Optuna")
    print("   2. 🧮 Features polinómicas en top 5 features")
    print("   3. 🔬 Ensemble de ensembles")
elif final_precision > 83.4:
    print("\n🥈 ¡MEJORA CONFIRMADA!")
    print("   🚀 PRÓXIMOS PASOS:")
    print("   1. 🔧 Hyperparameter tuning más intensivo")
    print("   2. 🧬 Más feature engineering especializado")
else:
    print("\n📊 Resultado similar al anterior")
    print("   🎯 Necesitamos estrategias más agresivas")

# ================================================================
# 💾 PASO 8: GUARDAR RESULTADOS
# ================================================================
print("\n💾 PASO 8: Guardando resultados...")

# Guardar predicciones
test_results = pd.DataFrame({
    'prediction': final_test_predictions
})
test_results.to_csv('test_predictions_ultra_optimized.csv', index=False)

# Guardar resumen
results_summary = {
    'best_method': best_method,
    'r2_score': best_r2,
    'precision_percent': final_precision,
    'improvement_vs_previous': mejora_vs_anterior,
    'lgb_tuning_time': lgb_time,
    'xgb_tuning_time': xgb_time,
    'total_features': X_train.shape[1]
}

summary_df = pd.DataFrame([results_summary])
summary_df.to_csv('optimization_summary.csv', index=False)

print(f"✓ test_predictions_ultra_optimized.csv: Predicciones finales")
print(f"✓ optimization_summary.csv: Resumen de optimización")

print(f"\n✅ ENSEMBLE ULTRA-OPTIMIZADO COMPLETADO")
print(f"🎯 PRECISIÓN FINAL: {final_precision:.1f}%")
print(f"⏱️ TIEMPO TOTAL ESTIMADO: ~{lgb_time + xgb_time + voting_time:.0f}s")
print("="*60)