
#!/usr/bin/env python3
"""
基于物种质心距离评估候选拆分属与正常属的内部物种分化程度。
如果候选属的物种间平均/最大距离显著大于正常属，则支持拆分。
"""

import pickle
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from scipy.spatial.distance import pdist
from sklearn.preprocessing import normalize
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt


# ==================== 配置 ====================
REF_DB_PATH = "/data1/yebin/SnailDist_v1/data/reference_db_final_with_optimized_MULTIBARCODES.pkl"

# 候选拆分属列表（ID 或名称），需要用户提供
#CANDIDATE_GENUS_IDS = [2307, 2437, 2581, 2039, 2461, 2601]  # 示例，请替换为实际 ID
cd_genus_df = pd.read_csv("/data1/yebin/SnailDist_v1/analyses/adaptive_split_candidates_genus_P99.csv")
CANDIDATE_GENUS_IDS = cd_genus_df['child_id'].values

SEED = 42


# ==================== 加载数据 ====================
with open(REF_DB_PATH, 'rb') as f:
    ref_db = pickle.load(f)

# 物种质心（未归一化）
species_centroids = ref_db['centroids']['species']          # dict: species_id -> vector
# 物种名称映射
species_names = ref_db['class_names']['species']

# 构建 species -> genus 映射
species_labels = ref_db['training_features']['species']['labels']
genus_labels = ref_db['training_features']['genus']['labels']
species_to_genus = {}
for spid, gid in zip(species_labels, genus_labels):
    if spid != -1 and gid != -1:
        species_to_genus[spid] = gid

# 构建 genus -> list of species ids
genus_to_species = defaultdict(list)
for spid, gid in species_to_genus.items():
    genus_to_species[gid].append(spid)

# 构建 genus -> family 映射（同前）
family_labels = ref_db['training_features']['family']['labels']
genus_to_family = {}
for gid, fid in zip(genus_labels, family_labels):
    if gid != -1 and fid != -1:
        genus_to_family.setdefault(gid, []).append(fid)
genus_family_map = {gid: Counter(flist).most_common(1)[0][0] for gid, flist in genus_to_family.items()}

genus_name_map = ref_db['class_names']['genus']




# ==================== 辅助函数 ====================
def get_species_centroids_normalized(species_ids):
    """返回物种质心列表（已归一化）"""
    vectors = []
    for spid in species_ids:
        vec = species_centroids.get(spid)
        if vec is not None:
            vectors.append(vec)
    if len(vectors) < 2:
        return None
    vectors = np.array(vectors)
    # 归一化
    vectors_norm = normalize(vectors, norm='l2')
    return vectors_norm

def compute_inter_species_distances(vectors_norm):
    """计算所有物种质心之间的余弦距离，返回平均距离和最大距离"""
    n = len(vectors_norm)
    if n < 2:
        return np.nan, np.nan
    # 计算成对余弦距离
    dists = pdist(vectors_norm, metric='cosine')
    return np.mean(dists), np.max(dists)

# ==================== 匹配对照属 ====================
def match_control_genus(cand_gid, cand_n_species, cand_n_samples, genus_to_samples, genus_to_species):
    """
    从同科中选择与候选属物种数、样本数最接近的属作为对照。
    """
    family_id = genus_family_map.get(cand_gid)
    if family_id is None:
        return None
    same_family = [g for g, f in genus_family_map.items() if f == family_id and g != cand_gid]
    if not same_family:
        return None
    candidates = []
    for g in same_family:
        n_sp = len(genus_to_species.get(g, []))
        n_samp = len(genus_to_samples.get(g, []))
        if n_sp >= 2 and n_samp >= 3:
            candidates.append((g, n_samp, n_sp))
    if not candidates:
        return None
    # 计算综合距离（样本数和物种数的相对差异）
    cand_n_samp = len(genus_to_samples.get(cand_gid, []))
    def score(g, n_samp, n_sp):
        diff_samp = abs(n_samp - cand_n_samp) / max(cand_n_samp, 1)
        diff_sp = abs(n_sp - cand_n_species) / max(cand_n_species, 1)
        return diff_samp + diff_sp
    best = min(candidates, key=lambda x: score(x[0], x[1], x[2]))
    return best[0]


# ==================== 主分析 ====================
# 预先计算每个属的样本数（用于匹配）
genus_to_samples = defaultdict(list)
for i, gid in enumerate(genus_labels):
    if gid != -1:
        genus_to_samples[gid].append(i)

results = []
for cand_gid in CANDIDATE_GENUS_IDS:
    print(f"\nProcessing candidate: {cand_gid} ({genus_name_map.get(cand_gid, 'Unknown')})")
    # 候选属的物种列表
    sp_list = genus_to_species.get(cand_gid, [])
    if len(sp_list) < 2:
        print(f"  Skip: only {len(sp_list)} species")
        continue
    cand_vecs = get_species_centroids_normalized(sp_list)
    if cand_vecs is None:
        continue
    cand_mean, cand_max = compute_inter_species_distances(cand_vecs)

    # 匹配对照属
    control_gid = match_control_genus(cand_gid, len(sp_list), len(genus_to_samples[cand_gid]),
                                      genus_to_samples, genus_to_species)
    if control_gid is None:
        print(f"  No suitable control found")
        continue
    control_sp_list = genus_to_species.get(control_gid, [])
    control_vecs = get_species_centroids_normalized(control_sp_list)
    if control_vecs is None:
        continue
    ctrl_mean, ctrl_max = compute_inter_species_distances(control_vecs)

    results.append({
        'genus_id': cand_gid,
        'genus_name': genus_name_map.get(cand_gid, 'Unknown'),
        'n_species_cand': len(sp_list),
        'mean_dist_cand': cand_mean,
        'max_dist_cand': cand_max,
        'control_id': control_gid,
        'control_name': genus_name_map.get(control_gid, 'Unknown'),
        'n_species_ctrl': len(control_sp_list),
        'mean_dist_ctrl': ctrl_mean,
        'max_dist_ctrl': ctrl_max,
    })




# ==================== 汇总统计与检验 ====================
df = pd.DataFrame(results)
df.to_csv("/data1/yebin/SnailDist_v1/analyses/POSSI_Split_genus_clustering_comparison.csv", index=False)
print("\n=== Results saved to genus_clustering_comparison.csv ===")

if len(df) >= 2:
    # 配对 t 检验或 Wilcoxon（数据可能不满足正态）
    from scipy.stats import wilcoxon
    diff_mean = df['mean_dist_cand'] - df['mean_dist_ctrl']
    diff_max = df['max_dist_cand'] - df['max_dist_ctrl']
    w_mean, p_mean = wilcoxon(df['mean_dist_cand'], df['mean_dist_ctrl'], alternative='greater')
    w_max, p_max = wilcoxon(df['max_dist_cand'], df['max_dist_ctrl'], alternative='greater')
    print(f"\nPaired Wilcoxon test (candidate > control):")
    print(f"  Mean distance: W={w_mean}, p={p_mean:.4f}")
    print(f"  Max distance : W={w_max}, p={p_max:.4f}")
    print(f"Median candidate mean dist = {np.median(df['mean_dist_cand']):.4f}, control = {np.median(df['mean_dist_ctrl']):.4f}")
#Paired Wilcoxon test (candidate > control):
#  Mean distance: W=10354.0, p=0.0000
#  Max distance : W=10233.0, p=0.0000
#Median candidate mean dist = 0.5849, control = 0.4265


# 可视化：配对散点图
plt.figure(figsize=(5,5))
plt.scatter(df['mean_dist_ctrl'], df['mean_dist_cand'], alpha=0.7)
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('Control genus mean inter-species distance')
plt.ylabel('Candidate genus mean inter-species distance')
plt.title('Species-level divergence comparison')
plt.savefig('/data1/yebin/SnailDist_v1/analyses/POSSI_Split_genus_clustering_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 可视化：配对散点图
plt.figure(figsize=(5,5))
plt.scatter(df['max_dist_ctrl'], df['max_dist_cand'], alpha=0.7)
plt.plot([0,1], [0,1], 'k--')
plt.xlabel('Control genus max inter-species distance')
plt.ylabel('Candidate genus max inter-species distance')
plt.title('Species-level divergence comparison - Max')
plt.savefig('/data1/yebin/SnailDist/analyses/POSSI_Split_genus_clustering_comparison_Max.png', dpi=300, bbox_inches='tight')
plt.show()



