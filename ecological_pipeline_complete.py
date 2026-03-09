"""
═══════════════════════════════════════════════════════════════════════════════
PIPELINE COMPLETO DE ANÁLISIS ECOLÓGICO Y CLUSTERING DE ECORREGIONES (HERs)
═══════════════════════════════════════════════════════════════════════════════

OBJETIVO:
Construir perfiles ecológicos agregados por ecorregión (HER), agruparlos con 
DBSCAN, visualizarlos con PCA, y usar los clusters como variable contextual 
para mejorar la predicción del índice biológico (IBD).

PASOS:
1. Crear tabla de perfiles HER (22 filas) con estadísticas agregadas
2. Normalizar con StandardScaler
3. Aplicar DBSCAN con búsqueda de eps óptimo
4. Visualizar con PCA (2D) y evaluar calidad del clustering
5. Guardar y resumir clusters con interpretación ecológica
6. Integrar clusters al dataset original (43k filas)
7. Visualizaciones diagnósticas avanzadas
8. Modelado predictivo con GroupKFold y análisis de feature importance

AUTOR: Pipeline optimizado para análisis ecológico
FECHA: Octubre 2025
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score, 
    davies_bouldin_score,
    mean_absolute_error,
    r2_score,
    mean_squared_error
)
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import warnings
import time

warnings.filterwarnings('ignore')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100

print("═" * 100)
print(" PIPELINE COMPLETO DE ANÁLISIS ECOLÓGICO Y CLUSTERING ".center(100, "═"))
print("═" * 100)

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 1: CREAR TABLA DE PERFILES HER (AGREGACIÓN ESTADÍSTICA)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 1: CREACIÓN DE PERFILES AGREGADOS POR ECORREGIÓN (HER)")
print("─" * 100)

# 1.1: Cargar datos
print("\n[1.1] Cargando dataset principal...")
df_main = pd.read_csv('Unified_Train_Base.csv')
print(f"✓ Dataset cargado: {df_main.shape[0]:,} muestras × {df_main.shape[1]} variables")
print(f"  • Ecorregiones únicas (HERs): {df_main['HERlvl1Name'].nunique()}")
print(f"  • Sitios únicos: {df_main['Site_Code'].nunique()}")

# 1.2: Convertir columnas *_Status a valores numéricos (MANTENER para clustering)
print("\n[1.2] Convirtiendo columnas de estado (Status) a valores numéricos...")
status_cols = [col for col in df_main.columns if '_Status' in col and col != 'IBD_EQR_Status']
status_mapping = {'Bon': 1.0, 'Moyen': 0.5, 'Mauvais': 0.0}

df_processed = df_main.copy()
for col in status_cols:
    if df_processed[col].dtype == 'object':
        df_processed[col] = df_processed[col].map(status_mapping)

print(f"✓ {len(status_cols)} columnas de estado convertidas a numérico")
print(f"  Mapeo usado: {status_mapping}")
print(f"  NOTA: Estas columnas se usarán para clustering pero se eliminarán en el modelado")

# 1.3: Calcular perfiles agregados por HER (INCLUIR Status para clustering)
print("\n[1.3] Calculando estadísticas agregadas por HER (con Status para clustering)...")

# Variables numéricas para agregación
numeric_cols = ['Altitude', 'Longitude_Lambert93', 'Latitude_Lambert93'] + status_cols

# Agregar mean y std
agg_dict = {col: ['mean', 'std'] for col in numeric_cols if col in df_processed.columns}

# Calcular porcentajes de Streamsize
streamsize_dummies = pd.get_dummies(df_processed['Streamsize'], prefix='Streamsize')
df_with_dummies = pd.concat([df_processed[['HERlvl1Name'] + numeric_cols], streamsize_dummies], axis=1)

# Agrupar por HER
her_profiles = df_with_dummies.groupby('HERlvl1Name').agg({
    **agg_dict,
    **{col: 'mean' for col in streamsize_dummies.columns}  # Porcentajes de Streamsize
}).reset_index()

# Aplanar nombres de columnas
her_profiles.columns = ['HERlvl1Name'] + [
    f"{col[0]}_{col[1]}" if col[1] else col[0] 
    for col in her_profiles.columns[1:]
]

# Rellenar NaN en std (ocurre si un HER tiene 1 sola muestra)
her_profiles = her_profiles.fillna(0)

print(f"✓ Perfiles HER creados: {her_profiles.shape[0]} ecorregiones × {her_profiles.shape[1]-1} features")
print(f"\n  Primeras 5 ecorregiones:")
for i, her in enumerate(her_profiles['HERlvl1Name'].head(5), 1):
    print(f"    {i}. {her}")

# Guardar perfiles sin normalizar
her_profiles.to_csv('her_profiles.csv', index=False)
print(f"\n✓ Guardado: her_profiles.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 2: NORMALIZACIÓN CON STANDARDSCALER
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 2: NORMALIZACIÓN DE FEATURES PARA CLUSTERING")
print("─" * 100)

# Preparar features para clustering (excluir HERlvl1Name)
X_clustering = her_profiles.drop(columns=['HERlvl1Name']).values
feature_names = her_profiles.drop(columns=['HERlvl1Name']).columns.tolist()

# Normalizar
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clustering)

print(f"\n✓ Features normalizadas con StandardScaler")
print(f"  • Shape: {X_scaled.shape[0]} muestras × {X_scaled.shape[1]} features")
print(f"  • Media después de escalado: {X_scaled.mean():.6f} (esperado: ~0)")
print(f"  • Std después de escalado: {X_scaled.std():.6f} (esperado: ~1)")

# Guardar versión escalada
df_scaled = pd.DataFrame(X_scaled, columns=feature_names)
df_scaled.insert(0, 'HERlvl1Name', her_profiles['HERlvl1Name'])
df_scaled.to_csv('her_profiles_scaled.csv', index=False)
print(f"\n✓ Guardado: her_profiles_scaled.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 3: CLUSTERING DBSCAN CON BÚSQUEDA DE EPS ÓPTIMO
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 3: CLUSTERING DBSCAN CON OPTIMIZACIÓN DE PARÁMETROS")
print("─" * 100)

# 3.1: Método del codo para encontrar eps óptimo
print("\n[3.1] Método del codo para encontrar eps óptimo...")
k_neighbors = 4  # min_samples candidato
nn = NearestNeighbors(n_neighbors=k_neighbors)
nn.fit(X_scaled)
distances, indices = nn.kneighbors(X_scaled)

# Distancias al k-ésimo vecino más cercano
k_distances = np.sort(distances[:, k_neighbors-1])

# Encontrar el "codo" usando segunda derivada
second_derivative = np.diff(k_distances, n=2)
elbow_idx = np.argmax(second_derivative) + 2
eps_optimal = k_distances[elbow_idx]

print(f"✓ eps óptimo detectado: {eps_optimal:.3f}")
print(f"  • Método: segunda derivada máxima en distancias ordenadas")
print(f"  • Índice del codo: {elbow_idx}/{len(k_distances)}")

# Visualizar método del codo
plt.figure(figsize=(10, 5))
plt.plot(range(len(k_distances)), k_distances, linewidth=2, color='steelblue')
plt.axvline(elbow_idx, color='red', linestyle='--', linewidth=2, 
           label=f'Codo detectado (eps={eps_optimal:.2f})')
plt.xlabel('Puntos ordenados', fontsize=12)
plt.ylabel(f'Distancia al {k_neighbors}-ésimo vecino', fontsize=12)
plt.title('Método del Codo para Selección de eps', fontsize=14, weight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('images/dbscan_elbow_method.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Guardado: images/dbscan_elbow_method.png")
plt.close()

# 3.2: Grid search para encontrar mejor configuración
print("\n[3.2] Buscando mejores parámetros DBSCAN con grid search...")

# Usar el eps_optimal como referencia, pero buscar en un rango amplio
eps_candidates = [eps_optimal * factor for factor in [0.3, 0.4, 0.5, 0.6, 0.7]]
min_samples_candidates = [3, 4, 5]

best_config = {'silhouette': -2, 'params': None, 'labels': None, 'n_clusters': 0}
grid_results = []

for eps in eps_candidates:
    for min_s in min_samples_candidates:
        dbscan = DBSCAN(eps=eps, min_samples=min_s, metric='euclidean')
        labels = dbscan.fit_predict(X_scaled)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        n_non_noise = len(labels) - n_noise
        pct_noise = 100 * n_noise / len(labels)
        
        # Calcular Silhouette solo si hay >= 2 clusters y no todo es ruido
        if n_clusters >= 2 and pct_noise < 50:
            try:
                sil_score = silhouette_score(X_scaled, labels)
            except:
                sil_score = -1
        else:
            sil_score = -1
        
        grid_results.append({
            'eps': eps,
            'min_samples': min_s,
            'n_clusters': n_clusters,
            'n_noise': n_noise,
            'pct_noise': pct_noise,
            'silhouette': sil_score
        })
        
        # Actualizar mejor configuración (priorizar 2-4 clusters con poco ruido)
        if n_clusters >= 2 and n_clusters <= 5 and pct_noise < 50:
            if sil_score > best_config['silhouette']:
                best_config = {
                    'silhouette': sil_score,
                    'params': (eps, min_s),
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'n_noise': n_noise
                }

df_grid = pd.DataFrame(grid_results)
print(f"✓ Grid search completado: {len(grid_results)} combinaciones")
print(f"\n  Top 5 configuraciones (balance clusters/ruido):")
# Ordenar por: clusters entre 2-5, bajo % ruido, alto silhouette
df_grid_valid = df_grid[(df_grid['n_clusters'] >= 2) & (df_grid['pct_noise'] < 50)]
if len(df_grid_valid) > 0:
    print(df_grid_valid.nlargest(5, 'silhouette')[['eps', 'min_samples', 'n_clusters', 'n_noise', 'pct_noise', 'silhouette']].to_string(index=False))
else:
    print("  ⚠ No se encontraron configuraciones con clusters válidos")
    print("\n  Todas las configuraciones probadas:")
    print(df_grid[['eps', 'min_samples', 'n_clusters', 'n_noise', 'pct_noise']].to_string(index=False))

# 3.3: Aplicar DBSCAN con mejores parámetros
if best_config['params'] is None:
    print(f"\n⚠ WARNING: No se encontró configuración válida")
    print(f"  Probando con eps más bajo: eps={eps_optimal * 0.4:.3f}, min_samples=3")
    eps_final = eps_optimal * 0.4
    min_samples_final = 3
    dbscan_final = DBSCAN(eps=eps_final, min_samples=min_samples_final, metric='euclidean')
    labels_final = dbscan_final.fit_predict(X_scaled)
    n_clusters_final = len(set(labels_final)) - (1 if -1 in labels_final else 0)
    n_noise_final = list(labels_final).count(-1)
else:
    eps_final, min_samples_final = best_config['params']
    labels_final = best_config['labels']
    n_clusters_final = best_config['n_clusters']
    n_noise_final = best_config['n_noise']

print(f"\n[3.3] Configuración final de DBSCAN:")
print(f"  • eps = {eps_final:.3f}")
print(f"  • min_samples = {min_samples_final}")
print(f"  • Clusters detectados: {n_clusters_final}")
print(f"  • Puntos de ruido: {n_noise_final}")

# 3.4: Métricas de calidad del clustering
if n_clusters_final >= 2:
    silhouette = silhouette_score(X_scaled, labels_final)
    davies_bouldin = davies_bouldin_score(X_scaled, labels_final)
    
    print(f"\n[3.4] Métricas de calidad del clustering:")
    print(f"  • Silhouette Score: {silhouette:.4f}")
    print(f"    └─ Interpretación: rango [-1, 1], mejor si > 0.5")
    print(f"  • Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(f"    └─ Interpretación: mejor → 0 (clusters compactos y separados)")
    
    # Interpretación automática
    if silhouette > 0.5:
        print(f"  ✓ EXCELENTE: Clusters bien definidos y separados")
    elif silhouette > 0.25:
        print(f"  ✓ ACEPTABLE: Separación moderada entre clusters")
    else:
        print(f"  ⚠ DÉBIL: Clusters con solapamiento significativo")
else:
    print(f"\n⚠ No se pueden calcular métricas (menos de 2 clusters válidos)")

# Añadir labels al DataFrame de perfiles
her_profiles['Cluster_ID'] = labels_final

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 4: VISUALIZACIÓN CON PCA (ANÁLISIS DE COMPONENTES PRINCIPALES)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 4: VISUALIZACIÓN CON PCA (2 COMPONENTES)")
print("─" * 100)

# 4.1: Aplicar PCA
print("\n[4.1] Reduciendo dimensionalidad con PCA...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

var_pc1 = pca.explained_variance_ratio_[0]
var_pc2 = pca.explained_variance_ratio_[1]
var_total = var_pc1 + var_pc2

print(f"✓ PCA aplicado exitosamente")
print(f"  • PC1 explica: {var_pc1:.2%} de la varianza")
print(f"  • PC2 explica: {var_pc2:.2%} de la varianza")
print(f"  • Varianza total capturada: {var_total:.2%}")

# 4.2: Interpretar componentes principales (loadings)
print(f"\n[4.2] Interpretación de componentes principales (top 5 cargas):")
loadings = pd.DataFrame(
    pca.components_.T,
    columns=['PC1', 'PC2'],
    index=feature_names
)

print(f"\n  PC1 - Variables más influyentes:")
top_pc1 = loadings['PC1'].abs().nlargest(5)
for i, (var, loading) in enumerate(top_pc1.items(), 1):
    sign = "+" if loadings.loc[var, 'PC1'] > 0 else "-"
    print(f"    {i}. {var}: {sign}{abs(loadings.loc[var, 'PC1']):.3f}")

print(f"\n  PC2 - Variables más influyentes:")
top_pc2 = loadings['PC2'].abs().nlargest(5)
for i, (var, loading) in enumerate(top_pc2.items(), 1):
    sign = "+" if loadings.loc[var, 'PC2'] > 0 else "-"
    print(f"    {i}. {var}: {sign}{abs(loadings.loc[var, 'PC2']):.3f}")

# 4.3: Crear visualización PCA
print(f"\n[4.3] Generando gráfico PCA...")
fig, ax = plt.subplots(figsize=(12, 8))

# Scatter plot coloreado por cluster
unique_clusters = sorted(set(labels_final))
colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))

for cluster_id, color in zip(unique_clusters, colors):
    mask = labels_final == cluster_id
    label = "Ruido" if cluster_id == -1 else f"Cluster {cluster_id}"
    marker = 'x' if cluster_id == -1 else 'o'
    size = 100 if cluster_id == -1 else 200
    
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
              c=[color], label=label, s=size, alpha=0.7, 
              edgecolors='black', linewidths=1.5, marker=marker)

# Anotar nombres de HERs
for i, her_name in enumerate(her_profiles['HERlvl1Name']):
    ax.annotate(her_name[:10], (X_pca[i, 0], X_pca[i, 1]), 
               fontsize=8, ha='center', va='bottom', 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))

ax.set_xlabel(f'PC1 ({var_pc1:.1%} varianza)', fontsize=13, weight='bold')
ax.set_ylabel(f'PC2 ({var_pc2:.1%} varianza)', fontsize=13, weight='bold')
ax.set_title('Clustering DBSCAN de Ecorregiones (HERs) en Espacio PCA', fontsize=15, weight='bold')
ax.legend(fontsize=11, loc='best', framealpha=0.9)
ax.grid(True, alpha=0.3)
ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
ax.axvline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('images/her_clusters_pca_visualization.png', dpi=150, bbox_inches='tight')
print(f"✓ Guardado: images/her_clusters_pca_visualization.png")
plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 5: GUARDAR Y RESUMIR RESULTADOS DEL CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 5: GUARDAR RESULTADOS Y RESUMEN INTERPRETATIVO")
print("─" * 100)

# 5.1: Guardar perfiles con clusters
her_profiles.to_csv('her_clusters_dbscan.csv', index=False)
print(f"\n✓ Guardado: her_clusters_dbscan.csv")

# 5.2: Crear resumen por cluster
print(f"\n[5.1] Resumen estadístico por cluster:")
print(f"\n{'='*100}")

summary_data = []
for cluster_id in sorted(set(labels_final)):
    mask = her_profiles['Cluster_ID'] == cluster_id
    cluster_hers = her_profiles[mask]
    n_hers = len(cluster_hers)
    
    label = "RUIDO" if cluster_id == -1 else f"CLUSTER {cluster_id}"
    
    # Calcular estadísticas clave
    alt_mean = cluster_hers['Altitude_mean'].mean()
    alt_std = cluster_hers['Altitude_std'].mean()
    
    print(f"\n{label} ({n_hers} ecorregiones)")
    print(f"{'─'*100}")
    print(f"  Ecorregiones incluidas:")
    for her in cluster_hers['HERlvl1Name']:
        print(f"    • {her}")
    print(f"\n  Características promedio:")
    print(f"    • Altitud media: {alt_mean:.1f} m (±{alt_std:.1f} m)")
    print(f"    • Centroide: Lon={cluster_hers['Longitude_Lambert93_mean'].mean():.0f}, Lat={cluster_hers['Latitude_Lambert93_mean'].mean():.0f}")
    
    # Interpretación ecológica simplificada
    if cluster_id != -1:
        if alt_mean > 800:
            interpretation = "🏔️ Zonas montañosas de alta altitud"
        elif alt_mean > 400:
            interpretation = "⛰️ Zonas de media montaña"
        else:
            interpretation = "🌊 Zonas de llanura / cuenca baja"
        print(f"  📊 Interpretación: {interpretation}")
    else:
        print(f"  📊 Interpretación: ⚠️ Ecorregiones atípicas sin patrón claro")
    
    summary_data.append({
        'Cluster_ID': cluster_id,
        'N_HERs': n_hers,
        'Altitude_mean': alt_mean,
        'Altitude_std': alt_std
    })

print(f"\n{'='*100}")

# Guardar resumen
df_summary = pd.DataFrame(summary_data)
df_summary.to_csv('her_clusters_summary.csv', index=False)
print(f"\n✓ Guardado: her_clusters_summary.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 6: INTEGRACIÓN CON DATOS ORIGINALES (43K FILAS)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 6: INTEGRACIÓN DE CLUSTERS AL DATASET ORIGINAL")
print("─" * 100)

# 6.1: Merge cluster_ID al dataset original
print("\n[6.1] Añadiendo HER_Cluster a las 43k muestras originales...")
her_cluster_map = her_profiles[['HERlvl1Name', 'Cluster_ID']].copy()
df_enriched = df_processed.merge(her_cluster_map, on='HERlvl1Name', how='left')
df_enriched.rename(columns={'Cluster_ID': 'HER_Cluster'}, inplace=True)

print(f"✓ Dataset enriquecido: {df_enriched.shape}")
print(f"\n  Distribución de muestras por cluster:")
cluster_dist = df_enriched['HER_Cluster'].value_counts().sort_index()
for cluster_id, count in cluster_dist.items():
    pct = 100 * count / len(df_enriched)
    label = "Ruido" if cluster_id == -1 else f"Cluster {int(cluster_id)}"
    print(f"    {label}: {count:,} muestras ({pct:.1f}%)")

# 6.2: Guardar dataset enriquecido
df_enriched.to_csv('Unified_Train_enriched.csv', index=False)
print(f"\n✓ Guardado: Unified_Train_enriched.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 7: VISUALIZACIONES DIAGNÓSTICAS AVANZADAS
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 7: VISUALIZACIONES DIAGNÓSTICAS")
print("─" * 100)

print("\n[7.1] Generando visualizaciones...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 7.1: Distribución de Altitud por cluster
ax1 = axes[0, 0]
df_enriched.boxplot(column='Altitude', by='HER_Cluster', ax=ax1)
ax1.set_title('Distribución de Altitud por Cluster', fontsize=13, weight='bold')
ax1.set_xlabel('Cluster ID', fontsize=11)
ax1.set_ylabel('Altitud (m)', fontsize=11)
plt.sca(ax1)
plt.xticks(rotation=0)

# 7.2: Distribución de IBD por cluster
ax2 = axes[0, 1]
df_enriched.boxplot(column='IBD', by='HER_Cluster', ax=ax2)
ax2.set_title('Distribución de IBD (target) por Cluster', fontsize=13, weight='bold')
ax2.set_xlabel('Cluster ID', fontsize=11)
ax2.set_ylabel('IBD', fontsize=11)
plt.sca(ax2)
plt.xticks(rotation=0)

# 7.3: Conteo de muestras por cluster
ax3 = axes[1, 0]
cluster_counts = df_enriched['HER_Cluster'].value_counts().sort_index()
colors_bar = ['red' if c == -1 else 'steelblue' for c in cluster_counts.index]
ax3.bar(range(len(cluster_counts)), cluster_counts.values, color=colors_bar, alpha=0.7, edgecolor='black')
ax3.set_xticks(range(len(cluster_counts)))
ax3.set_xticklabels([f"{'Ruido' if c==-1 else f'C{int(c)}'}" for c in cluster_counts.index])
ax3.set_title('Número de Muestras por Cluster', fontsize=13, weight='bold')
ax3.set_xlabel('Cluster ID', fontsize=11)
ax3.set_ylabel('Número de muestras', fontsize=11)
ax3.grid(True, alpha=0.3, axis='y')

# 7.4: Heatmap de correlación (HER_Cluster vs variables clave)
ax4 = axes[1, 1]
corr_vars = ['HER_Cluster', 'Altitude', 'IBD', 'Longitude_Lambert93', 'Latitude_Lambert93']
corr_vars = [v for v in corr_vars if v in df_enriched.columns]
corr_matrix = df_enriched[corr_vars].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
           square=True, linewidths=1, cbar_kws={'label': 'Correlación'}, ax=ax4)
ax4.set_title('Correlación: HER_Cluster vs Variables Clave', fontsize=13, weight='bold')

plt.suptitle('')  # Quitar título global de boxplot
plt.tight_layout()
plt.savefig('images/diagnostic_visualizations.png', dpi=150, bbox_inches='tight')
print(f"✓ Guardado: images/diagnostic_visualizations.png")
plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# PASO 8: MODELADO PREDICTIVO CON GROUPKFOLD
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 100)
print("PASO 8: MODELADO PREDICTIVO CON VALIDACIÓN CRUZADA")
print("─" * 100)

# 8.1: Preparar features y target
print("\n[8.1] Preparando features y target...")

# Eliminar columnas no predictoras (incluyendo *_Status para evitar data leakage)
cols_to_drop = ['IBD', 'Site_Code', 'HERlvl1Name', 'Year', 'IBD_BC', 'IBD_EQR_Status']
cols_to_drop = [col for col in cols_to_drop if col in df_enriched.columns]

# CRÍTICO: Eliminar también columnas *_Status en el modelado (data leakage)
status_cols_to_drop = [col for col in df_enriched.columns if '_Status' in col and col not in cols_to_drop]
cols_to_drop.extend(status_cols_to_drop)

print(f"  • Eliminando {len(status_cols_to_drop)} columnas *_Status para evitar data leakage")

X = df_enriched.drop(columns=cols_to_drop).copy()
Y = df_enriched['IBD'].copy()
groups = df_enriched['Site_Code'].values

# Identificar categóricas para one-hot encoding
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
categorical_cols.append('HER_Cluster')  # Tratar como categórica

# CRÍTICO: Reducir columnas de alta cardinalidad antes de one-hot
# SamplingOperations_code y CodeDepartement tienen demasiadas categorías
high_cardinality_cols = ['SamplingOperations_code', 'CodeDepartement']
for col in high_cardinality_cols:
    if col in categorical_cols:
        categorical_cols.remove(col)
        if col in X.columns:
            X = X.drop(columns=[col])

print(f"  • Columnas categóricas (después de filtrar alta cardinalidad): {len(categorical_cols)}")
print(f"    {categorical_cols}")

# One-hot encoding
X = pd.get_dummies(X, columns=categorical_cols, drop_first=False)

# Imputar NaN con mediana
for col in X.select_dtypes(include=[np.number]).columns:
    if X[col].isna().any():
        X[col].fillna(X[col].median(), inplace=True)

print(f"\n  • Dataset final:")
print(f"    X: {X.shape[0]:,} muestras × {X.shape[1]} features")
print(f"    Y: {Y.shape[0]:,} muestras")
print(f"    Grupos: {len(np.unique(groups))} sitios únicos")

# 8.2: Validación cruzada con GroupKFold - COMPARACIÓN DE 3 MODELOS
print("\n[8.2] Entrenando 3 modelos con GroupKFold (5 splits por Site_Code)...")
print("      Modelos: RandomForest, LightGBM, XGBoost")

n_splits = 5
gkf = GroupKFold(n_splits=n_splits)

# Configurar modelos
models = {
    'RandomForest': RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    ),
    'LightGBM': LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=8,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    ),
    'XGBoost': XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method='hist',
        verbosity=0
    )
}

results_by_model = {name: [] for name in models.keys()}
feature_importances = {name: [] for name in models.keys()}

start_time_total = time.time()

for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, Y, groups), 1):
    print(f"\n  {'─'*90}")
    print(f"  FOLD {fold_idx}/{n_splits}")
    print(f"  {'─'*90}")
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    Y_train, Y_val = Y.iloc[train_idx], Y.iloc[val_idx]
    
    # Entrenar cada modelo
    for model_name, model in models.items():
        start_time = time.time()
        model.fit(X_train, Y_train)
        train_time = time.time() - start_time
        
        # Predecir
        Y_pred = model.predict(X_val)
        
        # Métricas
        mae = mean_absolute_error(Y_val, Y_pred)
        r2 = r2_score(Y_val, Y_pred)
        rmse = np.sqrt(mean_squared_error(Y_val, Y_pred))
        
        print(f"    {model_name:12s}: MAE={mae:.4f}, R²={r2:.4f}, RMSE={rmse:.4f}, Time={train_time:.1f}s")
        
        results_by_model[model_name].append({
            'Model': model_name,
            'Fold': fold_idx,
            'MAE': mae,
            'R2': r2,
            'RMSE': rmse,
            'Train_time_s': train_time
        })
        
        # Feature importance
        feature_importances[model_name].append(pd.DataFrame({
            'Feature': X.columns,
            'Importance': model.feature_importances_,
            'Fold': fold_idx
        }))

train_time_total = time.time() - start_time_total

# Consolidar resultados
results_folds = []
for model_name in models.keys():
    results_folds.extend(results_by_model[model_name])

# 8.3: Resultados agregados por modelo
df_results = pd.DataFrame(results_folds)

print(f"\n{'='*100}")
print(f" COMPARACIÓN DE MODELOS ({n_splits}-Fold GroupKFold) ".center(100, "="))
print(f"{'='*100}")

# Resumen por modelo
model_summary = []
for model_name in models.keys():
    model_data = df_results[df_results['Model'] == model_name]
    model_summary.append({
        'Model': model_name,
        'MAE_mean': model_data['MAE'].mean(),
        'MAE_std': model_data['MAE'].std(),
        'R2_mean': model_data['R2'].mean(),
        'R2_std': model_data['R2'].std(),
        'RMSE_mean': model_data['RMSE'].mean(),
        'RMSE_std': model_data['RMSE'].std(),
        'Time_mean': model_data['Train_time_s'].mean()
    })

df_summary = pd.DataFrame(model_summary)

print(f"\n{'Model':<15} {'MAE':<20} {'R²':<20} {'RMSE':<20} {'Time (s)':<10}")
print(f"{'─'*100}")
for _, row in df_summary.iterrows():
    print(f"{row['Model']:<15} "
          f"{row['MAE_mean']:.4f} ± {row['MAE_std']:.4f}      "
          f"{row['R2_mean']:.4f} ± {row['R2_std']:.4f}      "
          f"{row['RMSE_mean']:.4f} ± {row['RMSE_std']:.4f}      "
          f"{row['Time_mean']:.1f}")

# Encontrar mejor modelo
best_model_r2 = df_summary.loc[df_summary['R2_mean'].idxmax(), 'Model']
best_model_mae = df_summary.loc[df_summary['MAE_mean'].idxmin(), 'Model']
fastest_model = df_summary.loc[df_summary['Time_mean'].idxmin(), 'Model']

print(f"\n{'='*100}")
print(f"  🏆 Mejor R²: {best_model_r2}")
print(f"  🎯 Mejor MAE: {best_model_mae}")
print(f"  ⚡ Más rápido: {fastest_model}")
print(f"{'='*100}")

print(f"\nTiempo total: {train_time_total:.1f}s")

# Guardar resultados
df_results.to_csv('model_results_groupkfold.csv', index=False)
df_summary.to_csv('model_comparison_summary.csv', index=False)
print(f"\n✓ Guardado: model_results_groupkfold.csv")
print(f"✓ Guardado: model_comparison_summary.csv")

# 8.4: Feature importance agregada (usar LightGBM como referencia)
print("\n[8.3] Analizando feature importance (LightGBM)...")
df_importance = pd.concat(feature_importances['LightGBM'])
importance_mean = df_importance.groupby('Feature')['Importance'].mean().sort_values(ascending=False)

print(f"\n  Top 15 features más importantes:")
for i, (feature, importance) in enumerate(importance_mean.head(15).items(), 1):
    # Detectar si es HER_Cluster
    marker = "🎯" if 'HER_Cluster' in feature else "  "
    print(f"  {marker} {i:2d}. {feature[:50]:<50} {importance:.4f}")

# Visualizar top 20
plt.figure(figsize=(12, 8))
top_20 = importance_mean.head(20)
colors_imp = ['orange' if 'HER_Cluster' in f else 'teal' for f in top_20.index]
plt.barh(range(len(top_20)), top_20.values, color=colors_imp, alpha=0.7, edgecolor='black')
plt.yticks(range(len(top_20)), [f[:40] for f in top_20.index])
plt.xlabel('Importancia promedio', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Top 20 Features Más Importantes (LightGBM)', fontsize=14, weight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('images/feature_importance_top20.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Guardado: images/feature_importance_top20.png")
plt.close()

# 8.5: Visualización comparativa de modelos
print("\n[8.4] Generando gráfico comparativo de modelos...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Gráfico 1: MAE por modelo
ax1 = axes[0]
x_pos = np.arange(len(df_summary))
mae_means = df_summary['MAE_mean'].values
mae_stds = df_summary['MAE_std'].values
colors_bar = ['#FF6B6B', '#4ECDC4', '#45B7D1']

bars1 = ax1.bar(x_pos, mae_means, yerr=mae_stds, capsize=5, 
               color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(df_summary['Model'], fontsize=11)
ax1.set_ylabel('MAE (Error Absoluto Medio)', fontsize=12)
ax1.set_title('Comparación de MAE por Modelo', fontsize=13, weight='bold')
ax1.grid(True, alpha=0.3, axis='y')

# Añadir valores sobre las barras
for i, (mean, std) in enumerate(zip(mae_means, mae_stds)):
    ax1.text(i, mean + std + 0.002, f'{mean:.4f}', 
            ha='center', va='bottom', fontsize=10, weight='bold')

# Gráfico 2: R² por modelo
ax2 = axes[1]
r2_means = df_summary['R2_mean'].values
r2_stds = df_summary['R2_std'].values

bars2 = ax2.bar(x_pos, r2_means, yerr=r2_stds, capsize=5,
               color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(df_summary['Model'], fontsize=11)
ax2.set_ylabel('R² (Coeficiente de Determinación)', fontsize=12)
ax2.set_title('Comparación de R² por Modelo', fontsize=13, weight='bold')
ax2.set_ylim([0.99, 1.0])
ax2.grid(True, alpha=0.3, axis='y')

# Añadir valores sobre las barras
for i, (mean, std) in enumerate(zip(r2_means, r2_stds)):
    ax2.text(i, mean + std + 0.0001, f'{mean:.4f}', 
            ha='center', va='bottom', fontsize=10, weight='bold')

plt.tight_layout()
plt.savefig('images/model_comparison_3models.png', dpi=150, bbox_inches='tight')
print(f"✓ Guardado: images/model_comparison_3models.png")
plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# INTERPRETACIÓN FINAL
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 100)
print(" INTERPRETACIÓN FINAL Y CONCLUSIONES ".center(100, "═"))
print("═" * 100)

print("\n🔍 CALIDAD DEL CLUSTERING:")
if n_clusters_final >= 2 and 'silhouette' in locals():
    if silhouette > 0.5:
        print(f"  ✓ EXCELENTE separación de clusters (Silhouette={silhouette:.3f})")
    elif silhouette > 0.25:
        print(f"  ✓ ACEPTABLE separación de clusters (Silhouette={silhouette:.3f})")
    else:
        print(f"  ⚠ DÉBIL separación de clusters (Silhouette={silhouette:.3f})")
    print(f"  ✓ Compacidad: {'BUENA' if davies_bouldin < 1.0 else 'MODERADA'} (Davies-Bouldin={davies_bouldin:.3f})")
else:
    print(f"  ⚠ Clustering con {n_clusters_final} cluster(s) - difícil evaluar calidad")

print(f"\nRENDIMIENTO PREDICTIVO (COMPARACION DE MODELOS):")
for _, row in df_summary.iterrows():
    r2_mean = row['R2_mean']
    print(f"\n  {row['Model']}:")
    print(f"    - R2 = {r2_mean:.4f} +- {row['R2_std']:.4f}")
    print(f"    - MAE = {row['MAE_mean']:.4f} +- {row['MAE_std']:.4f}")
    print(f"    - Tiempo = {row['Time_mean']:.1f}s/fold")
    if r2_mean > 0.99:
        print(f"    Evaluacion: EXCELENTE capacidad predictiva")
    elif r2_mean > 0.90:
        print(f"    Evaluacion: BUENA capacidad predictiva")
    else:
        print(f"    Evaluacion: MODERADA capacidad predictiva")

print(f"\n🎯 IMPACTO DE HER_CLUSTER:")
her_cluster_features = [f for f in importance_mean.index if 'HER_Cluster' in f]
if her_cluster_features:
    best_her_rank = min([list(importance_mean.index).index(f) for f in her_cluster_features]) + 1
    best_her_importance = max([importance_mean[f] for f in her_cluster_features])
    print(f"  ✓ Mejor HER_Cluster feature: rank #{best_her_rank}, importance={best_her_importance:.4f}")
    if best_her_rank <= 10:
        print(f"  ✓ HER_Cluster es una variable ALTAMENTE RELEVANTE para el modelo")
    elif best_her_rank <= 30:
        print(f"  ✓ HER_Cluster tiene RELEVANCIA MODERADA para el modelo")
    else:
        print(f"  ⚠ HER_Cluster tiene BAJA relevancia (posiblemente capturada por otras variables)")
else:
    print(f"  ⚠ HER_Cluster no apareció en top features")

print(f"\n💡 RECOMENDACIONES:")
print(f"  1. El clustering agrupa ecorregiones con perfiles ambientales similares")
print(f"  2. La variable HER_Cluster añade contexto ecológico al modelo predictivo")
print(f"  3. Las zonas 'ruido' (Cluster -1) representan ecorregiones atípicas")
print(f"  4. Considerar análisis específico para zonas de ruido si muestran mayor error")

print(f"\n{'═'*100}")
print(f" PIPELINE COMPLETADO EXITOSAMENTE ✓ ".center(100, "═"))
print(f"{'═'*100}")

print(f"\nArchivos generados:")
files_generated = [
    "her_profiles.csv",
    "her_profiles_scaled.csv",
    "her_clusters_dbscan.csv",
    "her_clusters_summary.csv",
    "Unified_Train_enriched.csv",
    "model_results_groupkfold.csv",
    "model_comparison_summary.csv",
    "images/dbscan_elbow_method.png",
    "images/her_clusters_pca_visualization.png",
    "images/diagnostic_visualizations.png",
    "images/feature_importance_top20.png",
    "images/model_comparison_3models.png"
]

for f in files_generated:
    print(f"  • {f}")

print(f"\n{'═'*100}\n")
