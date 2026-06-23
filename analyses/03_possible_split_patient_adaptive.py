

#!/usr/bin/env python3
"""
find_split_candidates_by_family_threshold.py

基于参考数据库（含类内距离 P95），在每个科（parent_level）内部，分析该科下所有属的类内 P95 分布，
取高分位数（如 95%）作为该科的异常阈值，筛选出 P95 高于该阈值的属（内部变异过大，可能需拆分）。
输出 CSV 包含候选属及统计信息。
"""

import pickle
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from tqdm import tqdm
import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find genera that may need splitting due to exceptionally high internal variation."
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
        default="genus_split_candidates.csv",
        help="Output CSV file for split candidates"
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
        help="Parent level used for grouping (e.g., family for genus)"
    )
    parser.add_argument(
        "--percentile_thresh",
        type=float,
        default=95.0,
        help="High percentile threshold (0-100) within each parent group; genera with P95 above this threshold are considered split candidates (default 95.0)"
    )
    parser.add_argument(
        "--skip_parents_with_lt",
        type=int,
        default=2,
        help="Skip parent groups with fewer than this many child taxa (default 2)"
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


def get_p95(ref_db, level):
    """返回每个类别的类内距离 P95 字典和名称映射"""
    within_stats = ref_db['within_distances'][level]
    class_names = ref_db['class_names'].get(level, {})
    p95_dict = {}
    for cid, stats in within_stats.items():
        p95 = stats.get('percentiles', {}).get(95, np.nan)
        if np.isnan(p95):
            # 若无 P95，使用全局默认值（可根据数据调整）
            p95 = 0.05
        p95_dict[cid] = p95
    return p95_dict, class_names


def main():
    args = parse_args()
    print(f"Loading reference database: {args.reference_db}")
    ref_db = load_reference_db(args.reference_db)

    child_level = args.level
    parent_level = args.parent_level

    # 获取 child 的 P95 和名称
    child_p95, child_names = get_p95(ref_db, child_level)
    # 构建 child -> parent 映射
    print(f"Building {child_level} -> {parent_level} mapping from training labels...")
    child_to_parent = build_parent_mapping(ref_db, child_level, parent_level)

    # 按 parent 分组 child ID
    parent_to_children = defaultdict(list)
    for cid in child_p95.keys():
        pid = child_to_parent.get(cid)
        if pid is not None:
            parent_to_children[pid].append(cid)

    candidates = []   # 存储可能拆分的属

    print(f"Processing {len(parent_to_children)} {parent_level} groups...")
    for pid, children in tqdm(parent_to_children.items(), desc="Processing groups"):
        if len(children) < args.skip_parents_with_lt:
            continue
        # 收集该组内所有 child 的 P95 值
        p95_list = [child_p95[cid] for cid in children if cid in child_p95]
        if len(p95_list) < 2:
            continue
        # 计算该组内 P95 的高分位数阈值
        threshold = np.percentile(p95_list, args.percentile_thresh)
        # 筛选 P95 高于阈值的属
        for cid in children:
            p95_val = child_p95.get(cid, 0.05)
            if p95_val > threshold:
                candidates.append({
                    'parent_id': pid,
                    'child_id': cid,
                    'child_name': child_names.get(cid, 'Unknown'),
                    'within_p95': p95_val,
                    'group_threshold': threshold,
                    'percentile_used': args.percentile_thresh,
                    'excess_ratio': p95_val / threshold if threshold > 0 else np.inf
                })

    # 按 excess_ratio 降序排序（变异最大的优先）
    # excess_ratio 的定义是 within_p95 / group_threshold，其中：
    # within_p95：该属（或目标层级）内部的成对距离第95百分位数，代表该属自身的变异范围。
    # group_threshold：该科（或父层级）内部所有属的 P95 值分布的高分位数阈值（例如第95百分位数），代表该科内“正常”属的变异上限。
    # 因此，excess_ratio 衡量的是：该属的内部变异程度相对于它所在科内其他属的变异程度高出多少。
    # 若 excess_ratio = 1，表示该属的 P95 恰好等于科内阈值（处于边缘）。
    # 若 excess_ratio > 1，表示该属的 P95 超过了科内大多数属的变异水平，即它的内部变异明显大于同科的其他属。
    
    candidates.sort(key=lambda x: x['excess_ratio'], reverse=True)
    print(f"Found {len(candidates)} candidate {child_level} for potential splitting.")

    # 输出 CSV
    df = pd.DataFrame(candidates)
    df.to_csv(args.output_csv, index=False)
    print(f"Results saved to {args.output_csv}")

    # 打印前几条
    if not df.empty:
        print("\nTop 5 candidates (largest excess ratio):")
        print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()



#python 03_possible_split_patient_adaptive.py \
#    --reference_db /data1/yebin/SnailDist/data/reference_db_final_with_optimized.pkl \
#    --output_csv adaptive_split_candidates_genus.csv \
#    --level genus \
#    --parent_level family \
#    --percentile_thresh 95.0 \
#    --skip_parents_with_lt 2

