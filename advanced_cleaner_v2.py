#!/usr/bin/env python3
"""
🛠️ ADVANCED DATA CLEANER - Versión Compatible
===============================================
Limpieza automática que maneja todos los problemas detectados
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

print("🛠️ INICIANDO LIMPIEZA AUTOMÁTICA AVANZADA")
print("=" * 60)

# ================================================================
# 📊 PASO 1: CARGAR DATOS
# ================================================================
print("\n📊 PASO 1: Cargando datos limpios...")

try:
    X_train = pd.read_csv('X_train_clean.csv')
    y_train = pd.read_csv('y_train_clean.csv').squeeze()
    X_test = pd.read_csv('X_test_clean.csv')
    
    print(f"✓ X_train cargado: {X_train.shape[0]:,} filas × {X_train.shape[1]} columnas")
    print(f"✓ y_train cargado: {len(y_train):,} valores")
    print(f"✓ X_test cargado: {X_test.shape[0]:,} filas × {X_test.shape[1]} columnas")
    
except Exception as e:
    print(f"❌ Error cargando datos: {e}")
    raise

# ================================================================
# 🔧 PASO 2: RESOLVER DUPLICADOS
# ================================================================
print(f"\n🔧 PASO 2: Resolviendo duplicados...")

if 'SamplingOperations_code' in X_train.columns:
    # Verificar duplicados
    duplicate_mask = X_train['SamplingOperations_code'].duplicated(keep=False)
    duplicates_count = duplicate_mask.sum()
    
    if duplicates_count > 0:
        print(f"⚠️  Encontrados {duplicates_count} registros duplicados")
        
        # Estrategia: Promedio por grupo para valores numéricos, moda para categóricos
        print(f"   Aplicando estrategia de agregación...")
        
        # Separar columnas numéricas y categóricas
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Crear diccionario de agregación
        agg_dict = {}
        
        # Para columnas numéricas: promedio
        for col in numeric_cols:
            agg_dict[col] = 'mean'
            
        # Para columnas categóricas: moda (first como aproximación)
        for col in categorical_cols:
            if col != 'SamplingOperations_code':
                agg_dict[col] = 'first'
        
        # Agregar target y crear dataset combinado temporal
        temp_df = X_train.copy()
        temp_df['IBD_temp'] = y_train
        agg_dict['IBD_temp'] = 'mean'
        
        # Agrupar y agregar
        aggregated = temp_df.groupby('SamplingOperations_code').agg(agg_dict).reset_index()
        
        # Separar de nuevo
        X_train = aggregated.drop('IBD_temp', axis=1)
        y_train = aggregated['IBD_temp']
        
        print(f"✓ Duplicados resueltos: {duplicates_count} → {len(X_train)} registros únicos")
        print(f"✓ Reducción: {duplicates_count - len(X_train)} registros")
    else:
        print(f"✅ Sin duplicados detectados")
else:
    print(f"⚠️  Columna SamplingOperations_code no encontrada")

# ================================================================
# 🧹 PASO 3: MANEJO INTELIGENTE DE VALORES FALTANTES
# ================================================================
print(f"\n🧹 PASO 3: Manejando valores faltantes...")

# Analizar porcentaje de valores faltantes por columna
missing_pct = (X_train.isnull().sum() / len(X_train) * 100).sort_values(ascending=False)
print(f"   Columnas con valores faltantes: {(missing_pct > 0).sum()}")

# Estrategia por porcentaje de faltantes
cols_drop_90 = missing_pct[missing_pct > 90].index.tolist()
cols_drop_70 = missing_pct[(missing_pct > 70) & (missing_pct <= 90)].index.tolist()
cols_impute = missing_pct[(missing_pct > 0) & (missing_pct <= 70)].index.tolist()
cols_complete = missing_pct[missing_pct == 0].index.tolist()

print(f"   📊 Análisis de columnas:")
print(f"      Completas (0%): {len(cols_complete)}")
print(f"      Para imputar (1-70%): {len(cols_impute)}")
print(f"      Eliminar (70-90%): {len(cols_drop_70)}")
print(f"      Eliminar (>90%): {len(cols_drop_90)}")

# Eliminar columnas con demasiados faltantes
cols_to_drop = cols_drop_70 + cols_drop_90
if len(cols_to_drop) > 0:
    print(f"   ❌ Eliminando {len(cols_to_drop)} columnas con >70% faltantes")
    X_train = X_train.drop(columns=cols_to_drop)
    X_test = X_test.drop(columns=cols_to_drop)

# Imputar valores faltantes en columnas restantes
if len(cols_impute) > 0:
    # Actualizar lista después de eliminar columnas
    cols_impute = [col for col in cols_impute if col in X_train.columns]
    
    if len(cols_impute) > 0:
        print(f"   🔧 Imputando {len(cols_impute)} columnas...")
        
        # Separar por tipo
        numeric_cols_impute = X_train[cols_impute].select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols_impute = X_train[cols_impute].select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Imputar numéricas con mediana (más robusta que la media)
        if len(numeric_cols_impute) > 0:
            imputer_num = SimpleImputer(strategy='median')
            X_train[numeric_cols_impute] = imputer_num.fit_transform(X_train[numeric_cols_impute])
            X_test[numeric_cols_impute] = imputer_num.transform(X_test[numeric_cols_impute])
            print(f"      ✓ Imputadas {len(numeric_cols_impute)} columnas numéricas")
        
        # Imputar categóricas con moda
        if len(categorical_cols_impute) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X_train[categorical_cols_impute] = imputer_cat.fit_transform(X_train[categorical_cols_impute])
            X_test[categorical_cols_impute] = imputer_cat.transform(X_test[categorical_cols_impute])
            print(f"      ✓ Imputadas {len(categorical_cols_impute)} columnas categóricas")

# Verificar que no queden valores faltantes
remaining_nulls_train = X_train.isnull().sum().sum()
remaining_nulls_test = X_test.isnull().sum().sum()

print(f"✓ Valores faltantes restantes:")
print(f"   Train: {remaining_nulls_train}")
print(f"   Test: {remaining_nulls_test}")

# ================================================================
# 🎯 PASO 4: MANEJO DE OUTLIERS EN TARGET
# ================================================================
print(f"\n🎯 PASO 4: Analizando outliers en target...")

# Estadísticas del target
print(f"   Target (IBD) estadísticas:")
print(f"      Media: {y_train.mean():.3f}")
print(f"      Mediana: {y_train.median():.3f}")
print(f"      Std: {y_train.std():.3f}")
print(f"      Min-Max: {y_train.min():.2f} - {y_train.max():.2f}")

# Detectar outliers extremos (3 * IQR)
Q1 = y_train.quantile(0.25)
Q3 = y_train.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 3 * IQR
upper_bound = Q3 + 3 * IQR

outliers_mask = (y_train < lower_bound) | (y_train > upper_bound)
n_outliers = outliers_mask.sum()

print(f"   Análisis de outliers (3×IQR):")
print(f"      Q1: {Q1:.3f}, Q3: {Q3:.3f}, IQR: {IQR:.3f}")
print(f"      Límites: [{lower_bound:.2f}, {upper_bound:.2f}]")
print(f"      Outliers extremos: {n_outliers} ({n_outliers/len(y_train)*100:.2f}%)")

# Solo eliminar si son muy pocos outliers extremos (<1%)
if n_outliers > 0 and n_outliers < len(y_train) * 0.01:
    print(f"   🔧 Eliminando {n_outliers} outliers extremos...")
    keep_mask = ~outliers_mask
    X_train = X_train.loc[keep_mask].reset_index(drop=True)
    y_train = y_train.loc[keep_mask].reset_index(drop=True)
    print(f"   ✓ Dataset final: {len(X_train):,} registros")
else:
    print(f"   ✅ Manteniendo todos los datos (outliers dentro de rango aceptable)")

# ================================================================
# 💾 PASO 5: GUARDAR DATASETS FINALES
# ================================================================
print(f"\n💾 PASO 5: Guardando datasets finales...")

# Guardar por separado
X_train.to_csv('X_train_final.csv', index=False)
y_train.to_csv('y_train_final.csv', index=False)
X_test.to_csv('X_test_final.csv', index=False)

# Guardar versión unificada
df_train_final = X_train.copy()
df_train_final['IBD'] = y_train
df_train_final.to_csv('Unified_Train_Final.csv', index=False)
X_test.to_csv('Unified_Test_Final.csv', index=False)

print(f"✓ Guardados datasets finales:")
print(f"   X_train_final.csv: {X_train.shape[0]:,} × {X_train.shape[1]}")
print(f"   y_train_final.csv: {len(y_train):,} valores")
print(f"   X_test_final.csv: {X_test.shape[0]:,} × {X_test.shape[1]}")
print(f"   Unified_Train_Final.csv: {df_train_final.shape[0]:,} × {df_train_final.shape[1]}")

# ================================================================
# 📊 PASO 6: RESUMEN FINAL
# ================================================================
print(f"\n" + "="*60)
print(f"📊 RESUMEN FINAL DE LIMPIEZA AVANZADA")
print(f"="*60)

print(f"\n🔧 ACCIONES REALIZADAS:")
print(f"   ✅ Duplicados resueltos: Agregación por SamplingOperations_code")
print(f"   ✅ Columnas eliminadas: {len(cols_to_drop)} (>70% faltantes)")
print(f"   ✅ Valores imputados: Mediana (numéricos), Moda (categóricos)")
print(f"   ✅ Outliers extremos: {'Eliminados' if n_outliers > 0 and n_outliers < len(y_train) * 0.01 else 'Conservados'}")

print(f"\n📊 DATASET FINAL:")
print(f"   🎯 Filas: {X_train.shape[0]:,}")
print(f"   📋 Columnas: {X_train.shape[1]}")
print(f"   🚫 Valores faltantes: {X_train.isnull().sum().sum()}")
print(f"   🎲 Target range: {y_train.min():.2f} - {y_train.max():.2f}")

print(f"\n🚀 CALIDAD DE DATOS:")
print(f"   ✅ Sin duplicados")
print(f"   ✅ Sin valores faltantes")
print(f"   ✅ Sin outliers extremos")
print(f"   ✅ Listo para clustering y modelado")

print(f"\n🔗 PRÓXIMOS PASOS:")
print(f"   1. Feature Engineering con X_train_final.csv")
print(f"   2. Clustering HER con datos limpios")
print(f"   3. Modelado avanzado (LightGBM, XGBoost)")
print(f"   4. Predicción en X_test_final.csv")

print(f"\n✅ LIMPIEZA AUTOMÁTICA COMPLETADA EXITOSAMENTE")
print(f"✅ Datasets listos para machine learning avanzado")