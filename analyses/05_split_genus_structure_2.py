
#!/usr/bin/env python3
"""
verify_recent_species_consistency.py

计算属内样本的最近邻物种一致性比例（即每个样本与其最近邻样本属于同一物种的比例）。
比较候选拆分属与对照属之间的差异。如果候选属的内部变异大，导致其最近邻一致性比例显著低于对照属，则支持拆分。
"""

import pickle
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from sklearn.preprocessing import normalize
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

# ==================== 配置 ====================
REF_DB_PATH = "/data1/yebin/SnailDist/data/reference_db_final_with_optimized.pkl"

# 候选拆分属列表（ID 或名称），需要用户提供
#CANDIDATE_GENUS_IDS = [2307, 2437, 2581, 2039, 2461, 2601]  # 示例，请替换为实际 ID
cd_genus_df = pd.read_csv("/data1/yebin/SnailDist/analyses/adaptive_split_candidates_genus_P99.csv")
CANDIDATE_GENUS_IDS = cd_genus_df['child_id'].values

SEED = 42



# ==================== 加载数据 ====================
with open(REF_DB_PATH, 'rb') as f:
    ref_db = pickle.load(f)

# 获取属层级的所有样本特征和标签
genus_features = ref_db['training_features']['genus']['features']  # (n_samples, 256)
genus_labels = ref_db['training_features']['genus']['labels']      # (n_samples,)
species_labels = ref_db['training_features']['species']['labels']  # (n_samples,)

# 构建 genus -> indices 映射
genus_to_indices = defaultdict(list)
for i, gid in enumerate(genus_labels):
    if gid != -1:
        genus_to_indices[gid].append(i)

# 构建 genus -> species 映射（每个物种的样本索引列表，用于计算一致性时仅使用属内样本）
# 但我们这里只计算属内最近邻，因此直接使用属内所有样本即可，物种标签用于判断是否同一物种。

# 构建 genus -> family 映射（用于匹配对照属）
family_labels = ref_db['training_features']['family']['labels']
genus_to_family = {}
for gid, fid in zip(genus_labels, family_labels):
    if gid != -1 and fid != -1:
        genus_to_family.setdefault(gid, []).append(fid)
genus_family_map = {gid: Counter(flist).most_common(1)[0][0] for gid, flist in genus_to_family.items()}

genus_name_map = ref_db['class_names']['genus']



# ==================== 辅助函数 ====================
def compute_nn_species_consistency(features, species_labels_per_sample):
    """
    计算属内样本的最近邻物种一致性比例。
    features: 属内所有样本的特征矩阵 (n_samples, dim)（未归一化）
    species_labels_per_sample: 对应每个样本的物种ID列表
    返回：一致性比例（0-1）
    """
    if len(features) < 2:
        return np.nan
    # 归一化特征（余弦距离）
    features_norm = normalize(features, norm='l2')
    # 计算所有样本间的余弦距离矩阵
    dist_matrix = cdist(features_norm, features_norm, metric='cosine')
    np.fill_diagonal(dist_matrix, np.inf)  # 排除自身
    # 对每个样本，找到最近邻的索引
    nearest_idx = np.argmin(dist_matrix, axis=1)
    # 计算最近邻是否与自身同一物种
    same_species = (species_labels_per_sample == species_labels_per_sample[nearest_idx])
    return np.mean(same_species)

# ==================== 匹配对照属 ====================
def match_control_genus(cand_gid, cand_n_samples, cand_n_species, genus_to_samples, genus_to_species):
    """
    从同科中选择与候选属样本数、物种数最接近的属作为对照。
    """
    family_id = genus_family_map.get(cand_gid)
    if family_id is None:
        return None
    same_family = [g for g, f in genus_family_map.items() if f == family_id and g != cand_gid]
    if not same_family:
        return None
    candidates = []
    for g in same_family:
        n_samp = len(genus_to_samples.get(g, []))
        n_sp = len(genus_to_species.get(g, []))
        if n_samp >= 2 and n_sp >= 1:
            candidates.append((g, n_samp, n_sp))
    if not candidates:
        return None
    # 综合评分：样本数差异和物种数差异归一化
    cand_n_samp = cand_n_samples
    cand_n_sp = cand_n_species
    def score(g, n_samp, n_sp):
        diff_samp = abs(n_samp - cand_n_samp) / max(cand_n_samp, 1)
        diff_sp = abs(n_sp - cand_n_sp) / max(cand_n_sp, 1)
        return diff_samp + diff_sp
    best = min(candidates, key=lambda x: score(x[0], x[1], x[2]))
    return best[0]

# ==================== 主分析 ====================
# 预先计算每个属的样本列表和物种数
genus_to_samples = genus_to_indices
genus_to_species_set = defaultdict(set)
for i, (gid, spid) in enumerate(zip(genus_labels, species_labels)):
    if gid != -1 and spid != -1:
        genus_to_species_set[gid].add(spid)

results = []
for cand_gid in CANDIDATE_GENUS_IDS:
    print(f"\nProcessing candidate: {cand_gid} ({genus_name_map.get(cand_gid, 'Unknown')})")
    cand_indices = genus_to_samples.get(cand_gid, [])
    if len(cand_indices) < 2:
        print(f"  Skip: only {len(cand_indices)} samples")
        continue
    cand_features = genus_features[cand_indices]
    cand_species = species_labels[cand_indices]  # 注意：species_labels 是全局数组，通过索引获取
    cand_n_species = len(set(cand_species))
    if cand_n_species < 1:
        print(f"  Skip: no species diversity")
        continue
    # 计算候选属的一致性比例
    cand_consistency = compute_nn_species_consistency(cand_features, cand_species)

    # 匹配对照属
    control_gid = match_control_genus(cand_gid, len(cand_indices), cand_n_species,
                                      genus_to_samples, genus_to_species_set)
    if control_gid is None:
        print(f"  No suitable control found")
        continue
    control_indices = genus_to_samples.get(control_gid, [])
    if len(control_indices) < 2:
        print(f"  Control genus {control_gid} has too few samples")
        continue
    control_features = genus_features[control_indices]
    control_species = species_labels[control_indices]
    control_consistency = compute_nn_species_consistency(control_features, control_species)

    results.append({
        'genus_id': cand_gid,
        'genus_name': genus_name_map.get(cand_gid, 'Unknown'),
        'n_samples_cand': len(cand_indices),
        'n_species_cand': cand_n_species,
        'consistency_cand': cand_consistency,
        'control_id': control_gid,
        'control_name': genus_name_map.get(control_gid, 'Unknown'),
        'n_samples_ctrl': len(control_indices),
        'n_species_ctrl': len(set(control_species)),
        'consistency_ctrl': control_consistency,
    })



# ==================== 统计与输出 ====================
df = pd.DataFrame(results)
df.to_csv("/data1/yebin/SnailDist/analyses/POSSI_Split_genus_nn_consistency.csv", index=False)
print("\n=== Results saved to genus_nn_consistency.csv ===")

if len(df) >= 2:
    cand_cons = df['consistency_cand'].values
    ctrl_cons = df['consistency_ctrl'].values
    # 候选属的最近邻一致性应该更低，所以 alternative='less'
    w_stat, p_val = wilcoxon(cand_cons, ctrl_cons, alternative='less')
    print(f"\nWilcoxon signed-rank test (candidate consistency < control consistency):")
    print(f"  W = {w_stat}, p = {p_val:.4f}")
    print(f"Median candidate consistency = {np.median(cand_cons):.4f}, median control consistency = {np.median(ctrl_cons):.4f}")
# Wilcoxon signed-rank test (candidate consistency < control consistency):
#   W = 2755.0, p = 0.0000
# Median candidate consistency = 0.9375, median control consistency = 1.0000


# 可视化：配对散点图
plt.figure(figsize=(5,5))
plt.scatter(df['consistency_ctrl'], df['consistency_cand'], alpha=0.7)
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('Control genus NN consistency')
plt.ylabel('Candidate genus NN consistency')
plt.title('Nearest-neighbor species consistency')
plt.savefig('/data1/yebin/SnailDist/analyses/POSSI_Split_genus_nn_consistency_scatter.png', dpi=300)
plt.show()
