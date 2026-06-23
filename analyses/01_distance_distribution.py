
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_distances
from collections import defaultdict
from tqdm import tqdm

# ==================== 配置 ====================
REF_DB_PATH = "/data1/yebin/SnailDist/data/reference_db_final_with_optimized.pkl"
LEVEL = 'species'   # 可改为 'family', 'order', 'species'
SAMPLE_CLASS_PAIRS = 5000   # 每个类别采样成对距离的最大数量（类内距离）
NEG_SAMPLE_PAIRS = 50000    # 类间质心对数量（若质心过多可采样）

# ==================== 加载参考库 ====================
print("Loading reference database...")
with open(REF_DB_PATH, 'rb') as f:
    ref_db = pickle.load(f)

# 特征与标签
features = ref_db['training_features'][LEVEL]['features']   # (n_samples, dim)
labels = ref_db['training_features'][LEVEL]['labels']       # (n_samples,)
centroids = ref_db['centroids'][LEVEL]                      # dict {class_id: centroid_array}
class_names = ref_db['class_names'][LEVEL]                  # dict {class_id: name}

# ==================== 1. 计算类内距离（采样） ====================
print("Computing within-class distances...")
unique_classes = np.unique(labels)
within_dists = []   # 存储所有选中的类内距离

# 预处理：归一化特征（余弦距离需要）
norm = np.linalg.norm(features, axis=1, keepdims=True)
norm[norm == 0] = 1e-12
features_norm = features / norm

for cid in tqdm(unique_classes, desc="Processing classes"):
    mask = (labels == cid)
    idx = np.where(mask)[0]
    n = len(idx)
    if n < 2:
        continue
    # 采样成对距离
    total_pairs = n * (n - 1) // 2
    if total_pairs > SAMPLE_CLASS_PAIRS:
        # 随机选择索引对
        np.random.seed(42)
        pairs = np.random.choice(n, size=(SAMPLE_CLASS_PAIRS, 2), replace=True)
        pairs = pairs[pairs[:,0] != pairs[:,1]]
        if len(pairs) > SAMPLE_CLASS_PAIRS:
            pairs = pairs[:SAMPLE_CLASS_PAIRS]
        # 计算余弦距离
        class_feats = features_norm[idx]
        dists = 1 - np.sum(class_feats[pairs[:,0]] * class_feats[pairs[:,1]], axis=1)
    else:
        # 全量计算
        class_feats = features_norm[idx]
        sim = np.dot(class_feats, class_feats.T)
        triu = np.triu_indices(n, k=1)
        dists = 1 - sim[triu]
    within_dists.extend(dists)

within_dists = np.array(within_dists)
print(f"Collected {len(within_dists)} within-class distances")

# ==================== 2. 计算类间距离（质心间） ====================
print("Computing between-class distances (centroid distances)...")
centroid_ids = list(centroids.keys())
if len(centroid_ids) > NEG_SAMPLE_PAIRS:
    np.random.seed(42)
    centroid_ids = np.random.choice(centroid_ids, size=NEG_SAMPLE_PAIRS, replace=False)

# 构建质心矩阵并归一化
centroid_vectors = np.array([centroids[cid] for cid in centroid_ids])
norm_c = np.linalg.norm(centroid_vectors, axis=1, keepdims=True)
norm_c[norm_c == 0] = 1e-12
centroid_vectors_norm = centroid_vectors / norm_c

# 计算所有成对余弦距离（上三角）
n_cent = len(centroid_ids)
sim = np.dot(centroid_vectors_norm, centroid_vectors_norm.T)
triu = np.triu_indices(n_cent, k=1)
between_dists = 1 - sim[triu]
print(f"Collected {len(between_dists)} between-class distances")

# ==================== 3. 绘制分布对比图 ====================
plt.figure(figsize=(6, 3.6))
sns.histplot(within_dists, bins=100, color='blue', alpha=0.6, label=f'Within-{LEVEL} (n={len(within_dists):,})', stat='density')
sns.histplot(between_dists, bins=100, color='red', alpha=0.6, label=f'Between-{LEVEL} (n={len(between_dists):,})', stat='density')
plt.xlabel('Cosine distance')
plt.ylabel('Density')
plt.title(f'Distance distribution for {LEVEL.capitalize()} level')
plt.legend(loc='upper left')
plt.tight_layout()
plt.savefig(f'{LEVEL}_distance_distribution.png', dpi=300)
plt.show()

# 打印统计信息
print("\n=== Within-genus distance statistics ===")
print(f"Min: {np.min(within_dists):.4f}")
print(f"Median: {np.median(within_dists):.4f}")
print(f"Mean: {np.mean(within_dists):.4f}")
print(f"Max: {np.max(within_dists):.4f}")
print(f"P95: {np.percentile(within_dists, 95):.4f}")

print("\n=== Between-genus distance statistics ===")
print(f"Min: {np.min(between_dists):.4f}")
print(f"Median: {np.median(between_dists):.4f}")
print(f"Mean: {np.mean(between_dists):.4f}")
print(f"Max: {np.max(between_dists):.4f}")
print(f"P5: {np.percentile(between_dists, 5):.4f}")

# 计算重叠比例
overlap_ratio = np.mean(within_dists > np.percentile(between_dists, 5))
print(f"\nProportion of within-{LEVEL} distances > 5th percentile of between-{LEVEL} distances: {overlap_ratio:.2%}")

