
#!/usr/bin/env python3
"""
09_optimize_thresholds_from_coi_db.py

基于 COI 参考库（p-distance 或 K2P），为每个分类单元（order, family, genus, species）
优化归属阈值。策略：控制错误接受率（FAR）≤ 5%，选择最大阈值（对应的正样本距离百分位数）。
输出 CSV 包含：level, class_id, threshold, percentile, far, inherited_from。
可选：将优化后的阈值存入参考库（新增顶层字段 optimized_thresholds）。
"""

import numpy as np
import pandas as pd
import pickle
import argparse
import random
from collections import defaultdict
from tqdm import tqdm

# ==================== 距离函数（必须与构建时一致） ====================
def p_distance(seq1: str, seq2: str) -> float:
    valid = 0
    diff = 0
    for a, b in zip(seq1, seq2):
        if a == 'N' or b == 'N':
            continue
        valid += 1
        if a != b:
            diff += 1
    if valid == 0:
        return 1.0
    return diff / valid

def k2p_distance(seq1: str, seq2: str) -> float:
    transitions = 0
    transversions = 0
    valid = 0
    for a, b in zip(seq1, seq2):
        if a == 'N' or b == 'N':
            continue
        valid += 1
        if a == b:
            continue
        if {a, b} in [{'A','G'}, {'C','T'}]:
            transitions += 1
        else:
            transversions += 1
    if valid == 0:
        return 1.0
    p = transitions / valid
    q = transversions / valid
    if 1 - 2*p - q <= 0 or 1 - 2*q <= 0:
        return 1.0
    d = -0.5 * np.log(1 - 2*p - q) - 0.25 * np.log(1 - 2*q)
    return max(0.0, d)

# ==================== 辅助函数 ====================
def get_medoid_sequence(medoids, class_id):
    return medoids.get(class_id, None)

def compute_positive_distances_to_medoid(sequences, indices, medoid_seq, dist_func):
    """计算一个类中所有样本到其中心序列的距离"""
    dists = []
    for i in indices:
        d = dist_func(sequences[i], medoid_seq)
        if not np.isnan(d) and not np.isinf(d):
            dists.append(d)
    return np.array(dists)

def compute_negative_distances_to_medoid(sequences, labels, class_id, medoid_seq,
                                         dist_func, n_samples=5000, random_seed=42):
    """采样其他类别的样本，计算它们到该类中心序列的距离"""
    neg_indices = np.where(labels != class_id)[0]
    if len(neg_indices) == 0:
        return np.array([])
    if len(neg_indices) > n_samples:
        rng = np.random.RandomState(random_seed)
        neg_indices = rng.choice(neg_indices, n_samples, replace=False)
    dists = []
    for i in neg_indices:
        d = dist_func(sequences[i], medoid_seq)
        if not np.isnan(d) and not np.isinf(d):
            dists.append(d)
    return np.array(dists)

def optimize_threshold(pos_dists, neg_dists, far_limit=0.05):
    """
    基于正样本距离的百分位数候选，选择满足 FAR ≤ far_limit 的最大阈值。
    返回 (最佳阈值, 对应百分位数, 实际FAR)
    """
    if len(pos_dists) == 0:
        return None, None, None
    # 生成从 50 到 99 的百分位数候选
    percentiles = np.arange(50, 100, 1)
    candidate_ts = np.percentile(pos_dists, percentiles)
    best_t = None
    best_pct = None
    best_far = None
    for t, pct in zip(candidate_ts, percentiles):
        if len(neg_dists) == 0:
            far = 0.0
        else:
            far = np.mean(neg_dists <= t)
        if far <= far_limit:
            best_t = t
            best_pct = pct
            best_far = far
        else:
            break  # 由于阈值递增，后面只会更大，FAR不会降低
    if best_t is None:
        best_t = candidate_ts[-1]
        best_pct = 99
        best_far = np.mean(neg_dists <= best_t) if len(neg_dists) > 0 else 0.0
    return best_t, best_pct, best_far

def build_hierarchy_mapping(train_labels, hierarchy_levels):
    """构建 child -> parent 映射，所有层级均有键（最高层级为空）"""
    mapping = {level: {} for level in hierarchy_levels}
    for i in range(len(hierarchy_levels)-1):
        child_level = hierarchy_levels[i]
        parent_level = hierarchy_levels[i+1]
        child_labels = train_labels[child_level]
        parent_labels = train_labels[parent_level]
        pairs = defaultdict(list)
        for c, p in zip(child_labels, parent_labels):
            if c != -1 and p != -1:
                pairs[c].append(p)
        level_map = {}
        for c, plist in pairs.items():
            from collections import Counter
            level_map[c] = Counter(plist).most_common(1)[0][0]
        mapping[child_level] = level_map
    return mapping

def fill_missing_thresholds(opt_thresholds, level_data, default_quantile=0.95):
    """将缺失的阈值用该类内部距离（百分位数）填充，没有则用 0.05 兜底"""
    for level, th_dict in opt_thresholds.items():
        for cid, (th, pct, far, inh) in th_dict.items():
            if th is None:
                # 尝试从 within_stats 获取百分位数
                stats = level_data[level]['within_stats'].get(cid, {})
                p = stats.get('percentiles', {}).get(int(default_quantile*100), np.nan)
                if np.isnan(p):
                    p = 0.05
                opt_thresholds[level][cid] = (p, int(default_quantile*100), -1.0, -1)
    return opt_thresholds

def save_thresholds_csv(opt_thresholds, output_csv):
    rows = []
    for level, th_dict in opt_thresholds.items():
        for cid, (th, pct, far, inh) in th_dict.items():
            rows.append({
                'level': level,
                'class_id': cid,
                'threshold': th,
                'percentile': pct,
                'far': far,
                'inherited_from': inh
            })
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Thresholds saved to {output_csv}")

def update_reference_db(reference_db_path, opt_thresholds, output_db_path):
    with open(reference_db_path, 'rb') as f:
        ref_db = pickle.load(f)
    ref_db['optimized_thresholds'] = opt_thresholds
    with open(output_db_path, 'wb') as f:
        pickle.dump(ref_db, f)
    print(f"Updated reference database saved to {output_db_path}")

def optimize_from_coi_reference(reference_db_path, output_csv, far_limit=0.05,
                                neg_samples=5000, update_db=False, output_db=None,
                                min_samples_for_opt=None):
    if min_samples_for_opt is None:
        min_samples_for_opt = {'species': 5, 'genus': 10, 'family': 10, 'superfamily': 10, 'order': 10, 'subclass': 10}

    print(f"Loading COI reference database from {reference_db_path}...")
    with open(reference_db_path, 'rb') as f:
        ref_db = pickle.load(f)

    # 确定距离度量类型
    metric = ref_db['metadata']['distance_metric']
    if metric == 'p':
        dist_func = p_distance
        print("Using p-distance (ignoring N)")
    elif metric == 'k2p':
        dist_func = k2p_distance
        print("Using K2P distance (ignoring N)")
    else:
        raise ValueError(f"Unknown distance metric: {metric}")

    sequences = ref_db['sequences']
    hierarchy_levels = ['species', 'genus', 'family', 'superfamily', 'order', 'subclass']   # 我们只优化这些层级，不优化 superclass 等
    train_labels = {}
    medoids = {}
    # 确保 level_data 中存在这些层级
    for level in hierarchy_levels:
        if level not in ref_db['level_data']:
            raise ValueError(f"Missing level_data for {level}")
        train_labels[level] = np.array(ref_db['level_data'][level]['labels'])
        medoids[level] = ref_db['level_data'][level].get('medoid_sequences', {})
        print(f"{level}: {len(train_labels[level])} samples, {len(medoids[level])} classes with medoid")

    # 构建层级映射（用于继承）
    hierarchy_map = build_hierarchy_mapping(train_labels, hierarchy_levels)

    opt_thresholds = {level: {} for level in hierarchy_levels}

    # 从高到低优化（order -> family -> genus -> species）
    for level in hierarchy_levels[::-1]:
        print(f"\nOptimizing thresholds for {level}...")
        labels = train_labels[level]
        unique_classes = np.unique(labels)
        unique_classes = [c for c in unique_classes if c != -1]
        if len(unique_classes) == 0:
            continue

        # 预先计算每个类别的样本索引
        class_indices = {cid: np.where(labels == cid)[0] for cid in unique_classes}

        for cid in tqdm(unique_classes, desc=f"  {level}"):
            idx = class_indices[cid]
            n_pos = len(idx)
            medoid_seq = get_medoid_sequence(medoids.get(level, {}), cid)
    
            # 如果没有中心序列（理论上不应发生，但防御）
            if medoid_seq is None:
                if n_pos > 0:
                    # 使用第一个样本作为临时中心
                    medoid_seq = sequences[idx[0]]
                else:
                    # 无任何样本，继承父级
                    parent = hierarchy_map[level].get(cid, None)
                    if parent is not None:
                        parent_level = hierarchy_levels[hierarchy_levels.index(level)+1]
                        if parent in opt_thresholds[parent_level]:
                            t_parent, pct_parent, far_parent, _ = opt_thresholds[parent_level][parent]
                            opt_thresholds[level][cid] = (t_parent, -1, far_parent, parent)
                        else:
                            opt_thresholds[level][cid] = (None, None, None, None)
                    else:
                        opt_thresholds[level][cid] = (None, None, None, None)
                    continue
    
            # 计算正样本距离
            pos_dists = compute_positive_distances_to_medoid(sequences, idx, medoid_seq, dist_func)
    
            # 如果无法得到有效正样本距离，尝试使用存储的类内百分位数
            if len(pos_dists) == 0:
                stats = ref_db['level_data'][level]['within_stats'].get(cid, {})
                p95 = stats.get('percentiles', {}).get(95, None)
                if p95 is not None and not np.isnan(p95):
                    opt_thresholds[level][cid] = (p95, 95, -1.0, -1)
                else:
                    # 默认值
                    opt_thresholds[level][cid] = (0.05, 0, -1.0, -1)
                continue
    
            # 重要修改：去除样本量硬性阈值，只要 pos_dists 非空就尝试优化
            # 即使 n_pos 很小，也计算负样本距离并优化
            neg_dists = compute_negative_distances_to_medoid(sequences, labels, cid, medoid_seq,
                                                      dist_func, n_samples=neg_samples)
            t_opt, pct_opt, far_opt = optimize_threshold(pos_dists, neg_dists, far_limit=far_limit)
            if t_opt is None:
                t_opt = np.percentile(pos_dists, 95)
                pct_opt = 95
                far_opt = np.mean(neg_dists <= t_opt) if len(neg_dists) > 0 else -1.0
            opt_thresholds[level][cid] = (t_opt, pct_opt, far_opt, -1)

    # 填充任何缺失的阈值（若仍为None，用类内P95填补）
    opt_thresholds = fill_missing_thresholds(opt_thresholds, ref_db['level_data'], default_quantile=0.95)

    # 保存 CSV
    save_thresholds_csv(opt_thresholds, output_csv)

    # 可选：更新参考库
    if update_db:
        if output_db is None:
            output_db = reference_db_path.replace('.pkl', '_with_optimized.pkl')
        update_reference_db(reference_db_path, opt_thresholds, output_db)

    print("Done.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Optimize thresholds for COI-based (p/K2P) reference database')
    parser.add_argument('--reference_db', required=True, help='Path to COI reference pickle file')
    parser.add_argument('--output_csv', default='coi_optimized_thresholds.csv', help='Output CSV file')
    parser.add_argument('--far_limit', type=float, default=0.05, help='False acceptance rate limit (default 0.05)')
    parser.add_argument('--neg_samples', type=int, default=5000, help='Number of negative samples per class (default 5000)')
    parser.add_argument('--update_db', action='store_true', help='Add optimized thresholds to reference DB')
    parser.add_argument('--output_db', default=None, help='Output path for updated reference DB (if --update_db)')
    #parser.add_argument('--min_species', type=int, default=5, help='Minimum samples to optimize species')
    #parser.add_argument('--min_genus', type=int, default=10, help='Minimum samples to optimize genus')
    #parser.add_argument('--min_family', type=int, default=10, help='Minimum samples to optimize family')
    #parser.add_argument('--min_order', type=int, default=10, help='Minimum samples to optimize order')
    args = parser.parse_args()

#    min_samples_for_opt = {
#        'species': args.min_species,
#        'genus': args.min_genus,
#        'family': args.min_family,
#        'order': args.min_order
#    }

    optimize_from_coi_reference(
        reference_db_path=args.reference_db,
        output_csv=args.output_csv,
        far_limit=args.far_limit,
        neg_samples=args.neg_samples,
        update_db=args.update_db,
        output_db=args.output_db
    )





#import pickle
#ref = pickle.load(open("/data1/yebin/SnailDist/data_comparison/onlyCOI_k2p_reference_pre.pkl", "rb"))
#for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']:
#    medoids = ref['level_data'][level]['medoid_sequences']
#    labels = ref['level_data'][level]['labels']
#    unique_classes = set(labels)
#    missing = [c for c in unique_classes if c not in medoids]
#    print(f"{level}: total classes={len(unique_classes)}, missing medoid={len(missing)}")
