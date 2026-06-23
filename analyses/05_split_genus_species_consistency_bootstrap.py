
"""
计算属内样本的最近邻物种一致性比例（bootstrap 重采样取平均）。
比较候选拆分属与同科内随机选择的对照属（加权随机，偏向样本数接近）。
对不同随机种子重复分析，评估结果稳定性。
"""

import pickle
import numpy as np
import pandas as pd
import random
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

SEED_LIST = [42, 123, 456, 789, 101112]   # 5个不同的随机种子
N_BOOTSTRAP = 5          # 自助法重采样次数（用于一致性估计，可选）
BOOTSTRAP_FRACTION = 1.0
VERBOSE = True



# ==================== 加载数据 ====================
with open(REF_DB_PATH, 'rb') as f:
    ref_db = pickle.load(f)

genus_features = ref_db['training_features']['genus']['features']
genus_labels = ref_db['training_features']['genus']['labels']
species_labels = ref_db['training_features']['species']['labels']
family_labels = ref_db['training_features']['family']['labels']

# 构建 genus -> indices 映射
genus_to_indices = defaultdict(list)
for i, gid in enumerate(genus_labels):
    if gid != -1:
        genus_to_indices[gid].append(i)

# 构建 genus -> family 映射
genus_to_family = {}
for gid, fid in zip(genus_labels, family_labels):
    if gid != -1 and fid != -1:
        genus_to_family.setdefault(gid, []).append(fid)
genus_family_map = {gid: Counter(flist).most_common(1)[0][0] for gid, flist in genus_to_family.items()}

genus_name_map = ref_db['class_names']['genus']
genus_to_samples = genus_to_indices
genus_to_species_set = defaultdict(set)
for i, (gid, spid) in enumerate(zip(genus_labels, species_labels)):
    if gid != -1 and spid != -1:
        genus_to_species_set[gid].add(spid)

# ==================== 辅助函数 ====================
def compute_nn_species_consistency_bootstrap(features, species_labels_per_sample, 
                                              n_bootstrap=N_BOOTSTRAP, fraction=BOOTSTRAP_FRACTION, seed=42):
    n_samples = len(features)
    if n_samples < 2:
        return np.nan, np.nan
    features_norm = normalize(features, norm='l2')
    rng = np.random.RandomState(seed)
    consistencies = []
    for _ in range(n_bootstrap):
        sample_size = int(n_samples * fraction)
        indices = rng.choice(n_samples, size=sample_size, replace=True)
        if len(np.unique(indices)) < 2:
            continue
        feat_sub = features_norm[indices]
        sp_sub = np.array(species_labels_per_sample)[indices]
        dist_matrix = cdist(feat_sub, feat_sub, metric='cosine')
        np.fill_diagonal(dist_matrix, np.inf)
        nearest_idx = np.argmin(dist_matrix, axis=1)
        same_species = (sp_sub == sp_sub[nearest_idx])
        consistencies.append(np.mean(same_species))
    if not consistencies:
        return np.nan, np.nan
    return np.mean(consistencies), np.std(consistencies)

def weighted_random_control_genus(cand_gid, cand_n_samples, cand_n_species, seed=None):
    """从同科内所有符合条件的属中，按样本数差异加权随机选择（差异越小权重越大）"""
    family_id = genus_family_map.get(cand_gid)
    if family_id is None:
        return None
    same_family = [g for g, f in genus_family_map.items() if f == family_id and g != cand_gid]
    if not same_family:
        return None
    candidates = []
    for g in same_family:
        n_samp = len(genus_to_samples.get(g, []))
        n_sp = len(genus_to_species_set.get(g, []))
        if n_samp >= 2 and n_sp >= 1:
            candidates.append((g, n_samp, n_sp))
    if not candidates:
        return None
    cand_n_samp = cand_n_samples
    # 计算样本数差异（相对差异）
    diffs = [abs(n_samp - cand_n_samp) / max(cand_n_samp, 1) for (_, n_samp, _) in candidates]
    # 权重 = 1/(diff + epsilon)，差异越小权重越大
    weights = [1.0 / (d + 0.01) for d in diffs]
    total = sum(weights)
    probs = [w / total for w in weights]
    rng = random.Random(seed)
    chosen_idx = rng.choices(range(len(candidates)), weights=probs, k=1)[0]
    return candidates[chosen_idx][0]




# ==================== 多种子循环分析 ====================
all_seed_results = []

for outer_seed in SEED_LIST:
    print(f"\n{'='*50}\nRunning with seed = {outer_seed}\n{'='*50}")
    random.seed(outer_seed)
    np.random.seed(outer_seed)
    
    results = []
    for cand_gid in CANDIDATE_GENUS_IDS:
        print(f"\nProcessing candidate: {cand_gid} ({genus_name_map.get(cand_gid, 'Unknown')})")
        cand_indices = genus_to_samples.get(cand_gid, [])
        if len(cand_indices) < 2:
            print(f"  Skip: only {len(cand_indices)} samples")
            continue
        cand_features = genus_features[cand_indices]
        cand_species = species_labels[cand_indices]
        cand_n_species = len(set(cand_species))
        if cand_n_species < 1:
            print(f"  Skip: no species diversity")
            continue
        # 计算候选属的 bootstrap 一致性（使用外种子衍生子种子）
        cand_cons_mean, cand_cons_std = compute_nn_species_consistency_bootstrap(
            cand_features, cand_species, seed=outer_seed+hash(cand_gid)%10000)
        if np.isnan(cand_cons_mean):
            print(f"  Bootstrap failed for candidate")
            continue
        
        # 加权随机选择对照属（使用当前种子）
        control_gid = weighted_random_control_genus(cand_gid, len(cand_indices), cand_n_species, seed=outer_seed)
        if control_gid is None:
            print(f"  No suitable control found")
            continue
        control_indices = genus_to_samples.get(control_gid, [])
        if len(control_indices) < 2:
            print(f"  Control genus {control_gid} has too few samples")
            continue
        control_features = genus_features[control_indices]
        control_species = species_labels[control_indices]
        control_cons_mean, control_cons_std = compute_nn_species_consistency_bootstrap(
            control_features, control_species, seed=outer_seed+hash(control_gid)%10000)
        if np.isnan(control_cons_mean):
            print(f"  Bootstrap failed for control")
            continue
        
        results.append({
            'genus_id': cand_gid,
            'genus_name': genus_name_map.get(cand_gid, 'Unknown'),
            'n_samples_cand': len(cand_indices),
            'n_species_cand': cand_n_species,
            'consistency_cand_mean': cand_cons_mean,
            'consistency_cand_std': cand_cons_std,
            'control_id': control_gid,
            'control_name': genus_name_map.get(control_gid, 'Unknown'),
            'control_n_samples': len(control_indices),
            'control_n_species': len(set(control_species)),
            'consistency_ctrl_mean': control_cons_mean,
            'consistency_ctrl_std': control_cons_std,
        })
    
    if len(results) >= 2:
        df = pd.DataFrame(results)
        cand_means = df['consistency_cand_mean'].values
        ctrl_means = df['consistency_ctrl_mean'].values
        # 配对 Wilcoxon 检验（候选 < 对照）
        w_stat, p_val = wilcoxon(cand_means, ctrl_means, alternative='less')
        median_cand = np.median(cand_means)
        median_ctrl = np.median(ctrl_means)
        print(f"\nWilcoxon test: W={w_stat}, p={p_val:.4f}")
        print(f"Median candidate consistency = {median_cand:.4f}, control = {median_ctrl:.4f}")
        print(f"Difference (cand - control) = {median_cand - median_ctrl:.4f}")
        all_seed_results.append({
            'seed': outer_seed,
            'p_value': p_val,
            'median_cand': median_cand,
            'median_ctrl': median_ctrl,
            'diff': median_cand - median_ctrl,
            'significant': p_val < 0.05
        })
        # 保存当前种子的详细结果
        df.to_csv(f"/data1/yebin/SnailDist/analyses/POSSI_Split_BOOTSTRAP_genus_nn_consistency_seed_{outer_seed}.csv", index=False)
    else:
        print(f"  Not enough valid pairs for seed {outer_seed}")



# ==================== 汇总所有种子的结果 ====================
if all_seed_results:
    summary_df = pd.DataFrame(all_seed_results)
    print("\n" + "="*60)
    print("SUMMARY ACROSS SEEDS")
    print("="*60)
    print(summary_df.to_string(index=False))
    print(f"\nProportion of seeds with p < 0.05: {summary_df['significant'].mean():.2%}")
    print(f"Mean difference (cand - control) across seeds: {summary_df['diff'].mean():.4f} ± {summary_df['diff'].std():.4f}")
    # 可视化：箱线图展示各种子下候选与对照的一致性分布
    plt.figure(figsize=(8,5))
    all_cand = []
    all_ctrl = []
    for res in all_seed_results:
        # 读取该种子保存的CSV并提取所有候选属的均值（或直接汇总中位数？这里为了展示整体分布，需要所有个体值）
        # 为了简便，我们直接使用之前循环中每个种子的 df 对象，但这里没有保存，所以重新从文件读取
        df_seed = pd.read_csv(f"/data1/yebin/SnailDist/analyses/POSSI_Split_BOOTSTRAP_genus_nn_consistency_seed_{res['seed']}.csv")
        all_cand.extend(df_seed['consistency_cand_mean'].tolist())
        all_ctrl.extend(df_seed['consistency_ctrl_mean'].tolist())
    data = pd.DataFrame({'Group': ['Candidate']*len(all_cand) + ['Control']*len(all_ctrl),
                         'Consistency': all_cand + all_ctrl})
    plt.subplot(1,2,1)
    data.boxplot(by='Group', grid=False)
    plt.ylabel('NN consistency (mean)')
    plt.title('Overall comparison (all seeds combined)')
    
    # 配对散点图（按种子分面）
    plt.subplot(1,2,2)
    all_dfs = []
    for res in all_seed_results:
        df_seed = pd.read_csv(f"/data1/yebin/SnailDist/analyses/POSSI_Split_BOOTSTRAP_genus_nn_consistency_seed_{res['seed']}.csv")
        df_seed['seed'] = res['seed']
        all_dfs.append(df_seed)
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        import seaborn as sns
        # 创建分面散点图
        g = sns.FacetGrid(combined_df, col='seed', col_wrap=3, height=4, sharex=True, sharey=True,
                      hue='seed', palette='tab10')
        g.map_dataframe(sns.scatterplot, x='consistency_ctrl_mean', y='consistency_cand_mean', alpha=0.7)
        # 添加对角线 y=x
        g.map_dataframe(plt.plot, [0, 1], [0, 1], 'k--', alpha=0.5)
        g.set_axis_labels('Control genus consistency', 'Candidate genus consistency')
        g.add_legend()
        g.fig.suptitle('Nearest-neighbor species consistency (by seed)', y=1.02)
        plt.savefig('/data1/yebin/SnailDist/analyses/POSSI_Split_BOOTSTRAP_genus_nn_consistency_multiseed_facet.png', dpi=300)
        plt.show()
    else:
        print("No data to plot.")
