
#!/usr/bin/env python3
"""
find_merge_candidates_by_family_threshold.py

基于参考数据库（含优化阈值）和层级结构（genus-family），在每个科内部计算属间质心距离与 max(P95) 的比值，
以该科内比值分布的低分位数作为自适应阈值，筛选出可能需要合并的属对。
输出 CSV 包含合并候选及对应统计量。
"""

import pickle
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from tqdm import tqdm
from sklearn.preprocessing import normalize
import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find genus pairs that may need merging based on family-specific distance ratio thresholds."
    )
    parser.add_argument(
        "--reference_db",
        type=str,
        required=True,
        help="Path to reference database pickle file (e.g., reference_db_final_with_optimized.pkl)"
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="genus_merge_candidates.csv",
        help="Output CSV file for merge candidates"
    )
    parser.add_argument(
        "--percentile_thresh",
        type=float,
        default=5.0,
        help="Percentile threshold (0-100) within each family for distance ratio; pairs with ratio <= this threshold are candidates (default 5.0)"
    )
    parser.add_argument(
        "--level",
        type=str,
        default="genus",
        choices=["genus", "family", "order"],
        help="Target level to analyze (default genus)"
    )
    parser.add_argument(
        "--parent_level",
        type=str,
        default="family",
        choices=["family", "order", "subclass"],
        help="Parent level used for grouping (e.g., family for genus, order for family)"
    )
    parser.add_argument(
        "--skip_parents_with_lt",
        type=int,
        default=2,
        help="Skip families with fewer than this many genera (default 2)"
    )
    return parser.parse_args()


def load_reference_db(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def build_parent_mapping(ref_db, child_level, parent_level):
    """
    从训练标签中构建每个 child 所属的 parent 映射（取众数）。
    返回字典 {child_id: parent_id}
    """
    child_labels = ref_db['training_features'][child_level]['labels']
    parent_labels = ref_db['training_features'][parent_level]['labels']
    mapping = {}
    for c, p in zip(child_labels, parent_labels):
        if c == -1 or p == -1:
            continue
        if c not in mapping:
            mapping[c] = []
        mapping[c].append(p)
    final_map = {}
    for c, plist in mapping.items():
        final_map[c] = Counter(plist).most_common(1)[0][0]
    return final_map


def get_centroid_vectors_and_p95(ref_db, level):
    """返回归一化的质心矩阵、质心id列表、P95字典和名称映射"""
    centroids = ref_db['centroids'][level]
    within_stats = ref_db['within_distances'][level]
    class_names = ref_db['class_names'].get(level, {})

    ids = list(centroids.keys())
    vectors = np.array([centroids[cid] for cid in ids])
    vectors_norm = normalize(vectors, norm='l2')
    p95_dict = {}
    for cid in ids:
        stats = within_stats.get(cid, {})
        p95 = stats.get('percentiles', {}).get(95, np.nan)
        if np.isnan(p95):
            # 若没有P95，使用全局默认值（可根据数据调整）
            p95 = 0.05
        p95_dict[cid] = p95
    return vectors_norm, ids, p95_dict, class_names


def main():
    args = parse_args()
    print(f"Loading reference database: {args.reference_db}")
    ref_db = load_reference_db(args.reference_db)

    # 提取目标层级和父层级的数据
    child_level = args.level
    parent_level = args.parent_level

    # 获取目标层级的归一化质心、ID、P95和名称
    child_vecs, child_ids, child_p95, child_names = get_centroid_vectors_and_p95(ref_db, child_level)
    id_to_idx = {cid: i for i, cid in enumerate(child_ids)}

    # 构建 child -> parent 映射
    print(f"Building {child_level} -> {parent_level} mapping from training labels...")
    child_to_parent = build_parent_mapping(ref_db, child_level, parent_level)

    # 按 parent 分组 child ID
    parent_to_children = defaultdict(list)
    for cid in child_ids:
        pid = child_to_parent.get(cid)
        if pid is not None:
            parent_to_children[pid].append(cid)

    # 存储所有合并候选
    all_candidates = []

    print(f"Processing {len(parent_to_children)} {parent_level} groups...")
    for pid, children in tqdm(parent_to_children.items(), desc="Processing groups"):
        if len(children) < args.skip_parents_with_lt:
            continue
        # 获取这些 child 的索引
        idx_list = [id_to_idx[c] for c in children if c in id_to_idx]
        if len(idx_list) < 2:
            continue
        # 提取质心子矩阵并计算距离和比值
        sub_vecs = child_vecs[idx_list]
        n_sub = len(idx_list)
        # 计算余弦距离矩阵
        sim = np.dot(sub_vecs, sub_vecs.T)
        dist_matrix = 1 - sim

        # 存储该组内所有对的信息
        pair_ratios = []
        pair_info = []  # (cid1, cid2, dist, ratio)
        for i in range(n_sub):
            for j in range(i+1, n_sub):
                cid1 = children[i]
                cid2 = children[j]
                d = dist_matrix[i, j]
                p95_1 = child_p95.get(cid1, 0.05)
                p95_2 = child_p95.get(cid2, 0.05)
                max_p95 = max(p95_1, p95_2)
                ratio = d / max_p95 if max_p95 > 0 else 1e6
                pair_ratios.append(ratio)
                pair_info.append((cid1, cid2, d, ratio, p95_1, p95_2))

        if len(pair_ratios) == 0:
            continue
        # 计算该 group 内 ratio 的指定百分位数阈值
        thresh = np.percentile(pair_ratios, args.percentile_thresh)
        # 筛选 ratio <= thresh 的对
        for (cid1, cid2, d, ratio, p95_1, p95_2) in pair_info:
            if ratio <= thresh:
                all_candidates.append({
                    'parent_id': pid,
                    'child1_id': cid1,
                    'child1_name': child_names.get(cid1, 'Unknown'),
                    'child2_id': cid2,
                    'child2_name': child_names.get(cid2, 'Unknown'),
                    'centroid_distance': d,
                    'p95_1': p95_1,
                    'p95_2': p95_2,
                    'max_p95': max(p95_1, p95_2),
                    'distance_ratio': ratio,
                    'group_threshold': thresh,
                    'percentile_used': args.percentile_thresh
                })

    # 按 distance_ratio 升序排序
    all_candidates.sort(key=lambda x: x['distance_ratio'])
    print(f"Found {len(all_candidates)} candidate pairs for potential merging.")

    # 输出 CSV
    df = pd.DataFrame(all_candidates)
    df.to_csv(args.output_csv, index=False)
    print(f"Results saved to {args.output_csv}")

    # 可选：打印前几条
    if not df.empty:
        print("\nTop 5 candidates (smallest distance ratio):")
        print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()


#参数	含义
#--reference_db	优化后的参考数据库路径（含 optimized_thresholds）
#--output_csv	输出 CSV 文件名
#--percentile_thresh	科内距离比值分布的低分位数（0-100），默认 5%
#--level	待分析的目标层级（genus / family / order）
#--parent_level	用于分组的父层级（例如 family / order / subclass）
#--skip_parents_with_lt	跳过包含少于该数量的目标层级的组（默认 2）#


#输出 CSV 列
#parent_id：父级 ID（如科 ID）
#child1_id, child2_id：两个属的 ID
#child1_name, child2_name：属名
#centroid_distance：质心间的余弦距离
#p95_1, p95_2, max_p95：各自的类内 P95 及其较大值
#distance_ratio：centroid_distance / max_p95
#group_threshold：该科内 distance_ratio 的百分位数阈值
#percentile_used：命令行传入的百分位参数

