

#!/usr/bin/env python3
"""
optimize_thresholds_from_reference.py

基于已构建的参考数据库（reference_db_final.pkl），为每个分类单元（目、科、属、种）
优化归属阈值。策略：控制错误接受率（FAR）≤ 5%，选择最大阈值。
输出 CSV 包含：level, class_id, threshold, percentile, far, inherited_from。
可选更新参考库（添加 optimized_thresholds 字段，值为 (threshold, percentile, far, inherited_from) 元组）。
"""

import numpy as np
import pandas as pd
import pickle
import argparse
from collections import defaultdict
from tqdm import tqdm

# ==================== 辅助函数 ====================
def get_parent(class_id, level, hierarchy_map):
    return hierarchy_map[level].get(class_id, None)

def compute_positive_distances(features, indices):
    if len(indices) < 2:
        return np.array([])
    class_feats = features[indices]
    norms = np.linalg.norm(class_feats, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12
    class_feats_norm = class_feats / norms
    sim = np.dot(class_feats_norm, class_feats_norm.T)
    triu_idx = np.triu_indices(len(indices), k=1)
    dists = 1 - sim[triu_idx]
    return dists

def compute_negative_distances(features, labels, class_id, level, centroids_norm,
                               n_samples=5000, random_seed=42):
    neg_indices = np.where(labels != class_id)[0]
    if len(neg_indices) == 0:
        return np.array([])
    if len(neg_indices) > n_samples:
        rng = np.random.RandomState(random_seed)
        neg_indices = rng.choice(neg_indices, n_samples, replace=False)
    neg_feats = features[neg_indices]
    centroid = centroids_norm[level][class_id]
    norm_negs = neg_feats / (np.linalg.norm(neg_feats, axis=1, keepdims=True) + 1e-12)
    dists = 1 - np.dot(norm_negs, centroid)
    return dists

def optimize_threshold(pos_dists, neg_dists, far_limit=0.05):
    """
    返回 (最佳阈值, 对应百分位数, 实际FAR)
    """
    if len(pos_dists) == 0:
        return None, None, None
    percentiles = np.arange(50, 100, 1)
    candidate_ts = np.percentile(pos_dists, percentiles)
    best_t = None
    best_pct = None
    best_far = None
    for t, pct in zip(candidate_ts, percentiles):
        far = np.mean(neg_dists <= t)
        if far <= far_limit:
            best_t = t
            best_pct = pct
            best_far = far
        else:
            break
    if best_t is None:
        best_t = candidate_ts[-1]
        best_pct = 99
        best_far = np.mean(neg_dists <= best_t)
    return best_t, best_pct, best_far

def build_hierarchy_mapping(train_labels, hierarchy_levels):
    mapping = {}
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

def fill_missing_thresholds(opt_thresholds, within_stats, default_quantile=0.95):
    """将缺失的阈值用类内指定分位数填充，百分位设为 default_quantile*100，far 设为 -1，inherited_from 设为 -1"""
    for level in opt_thresholds:
        for cid, (thresh, pct, far, inherited) in opt_thresholds[level].items():
            if thresh is None:
                stats = within_stats[level].get(cid, {})
                p = stats.get('percentiles', {}).get(int(default_quantile*100), np.nan)
                if np.isnan(p):
                    p = 0.05
                opt_thresholds[level][cid] = (p, int(default_quantile*100), -1.0, -1)
    return opt_thresholds

def save_thresholds_csv(opt_thresholds, output_csv):
    rows = []
    for level, th_dict in opt_thresholds.items():
        for cid, (th, pct, far, inherited) in th_dict.items():
            rows.append({
                'level': level,
                'class_id': cid,
                'threshold': th,
                'percentile': pct,
                'far': far,
                'inherited_from': inherited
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

def optimize_from_reference(reference_db_path, output_csv, far_limit=0.05,
                            neg_samples=5000, update_db=False, output_db=None):
    print(f"Loading reference database from {reference_db_path}...")
    with open(reference_db_path, 'rb') as f:
        ref_db = pickle.load(f)

    hierarchy_levels = ['species', 'genus', 'family', 'superfamily', 'order', 'subclass']
    train_features = {}
    train_labels = {}
    centroids = {}
    within_stats = {}

    for level in hierarchy_levels:
        if level not in ref_db['training_features']:
            print(f"Warning: {level} not found in training_features, skipping.")
            continue
        train_features[level] = ref_db['training_features'][level]['features']
        train_labels[level] = ref_db['training_features'][level]['labels']
        centroids[level] = ref_db['centroids'][level]
        within_stats[level] = ref_db['within_distances'][level]
        print(f"{level}: {train_features[level].shape[0]} samples, {len(centroids[level])} classes")

    hierarchy_map = build_hierarchy_mapping(train_labels, hierarchy_levels)

    # 归一化质心
    centroids_norm = {}
    for level in hierarchy_levels:
        centroids_norm[level] = {}
        for cid, cent in centroids[level].items():
            norm = np.linalg.norm(cent)
            centroids_norm[level][cid] = cent / (norm + 1e-12)

    opt_thresholds = {level: {} for level in hierarchy_levels}
    min_samples_for_opt = {'species': 5, 'genus': 10, 'family': 10, 'superfamily': 10, 'order': 10, 'subclass': 10}

    # 从高到低优化
    for level in hierarchy_levels[::-1]:
        print(f"\nOptimizing thresholds for {level}...")
        labels = train_labels[level]
        unique_classes = np.unique(labels)
        unique_classes = [c for c in unique_classes if c != -1]
        if len(unique_classes) == 0:
            print(f"  No valid classes for {level}, skip.")
            continue

        class_indices = {cid: np.where(labels == cid)[0] for cid in unique_classes}
        for cid in tqdm(unique_classes, desc=f"  {level}"):
            idx = class_indices[cid]
            n_pos = len(idx)
            if n_pos >= min_samples_for_opt.get(level, 10):
                pos_dists = compute_positive_distances(train_features[level], idx)
                if len(pos_dists) == 0:
                    # 只有一个样本，继承父级
                    parent = get_parent(cid, level, hierarchy_map)
                    if parent is not None and parent in opt_thresholds[hierarchy_levels[hierarchy_levels.index(level)+1]]:
                        t_parent, pct_parent, far_parent, _ = opt_thresholds[hierarchy_levels[hierarchy_levels.index(level)+1]][parent]
                        opt_thresholds[level][cid] = (t_parent, -1, far_parent, parent)
                    else:
                        opt_thresholds[level][cid] = (None, None, None, None)
                    continue
                neg_dists = compute_negative_distances(train_features[level], labels, cid, level,
                                                       centroids_norm, n_samples=neg_samples)
                if len(neg_dists) == 0:
                    t_default = np.percentile(pos_dists, 95)
                    opt_thresholds[level][cid] = (t_default, 95, -1.0, -1)
                    continue
                t_opt, pct_opt, far_opt = optimize_threshold(pos_dists, neg_dists, far_limit=far_limit)
                if t_opt is None:
                    t_opt = np.percentile(pos_dists, 95)
                    pct_opt = 95
                    far_opt = np.mean(neg_dists <= t_opt) if len(neg_dists)>0 else -1.0
                opt_thresholds[level][cid] = (t_opt, pct_opt, far_opt, -1)
            else:
                parent = get_parent(cid, level, hierarchy_map)
                if parent is not None:
                    parent_level = hierarchy_levels[hierarchy_levels.index(level)+1]
                    if parent in opt_thresholds[parent_level]:
                        t_parent, pct_parent, far_parent, _ = opt_thresholds[parent_level][parent]
                        opt_thresholds[level][cid] = (t_parent, -1, far_parent, parent)
                    else:
                        opt_thresholds[level][cid] = (None, None, None, None)
                else:
                    opt_thresholds[level][cid] = (None, None, None, None)

    opt_thresholds = fill_missing_thresholds(opt_thresholds, within_stats, default_quantile=0.95)
    save_thresholds_csv(opt_thresholds, output_csv)

    if update_db:
        if output_db is None:
            output_db = reference_db_path.replace('.pkl', '_with_optimized.pkl')
        update_reference_db(reference_db_path, opt_thresholds, output_db)

    print("Done.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference_db', required=True)
    parser.add_argument('--output_csv', default='optimized_thresholds.csv')
    parser.add_argument('--far_limit', type=float, default=0.05)
    parser.add_argument('--neg_samples', type=int, default=5000)
    parser.add_argument('--update_db', action='store_true')
    parser.add_argument('--output_db', default=None)
    args = parser.parse_args()

    optimize_from_reference(
        reference_db_path=args.reference_db,
        output_csv=args.output_csv,
        far_limit=args.far_limit,
        neg_samples=args.neg_samples,
        update_db=args.update_db,
        output_db=args.output_db
    )


