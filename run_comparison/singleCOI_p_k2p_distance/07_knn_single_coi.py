

#!/usr/bin/env python3

#!/usr/bin/env python3
# hierarchical_coi_knn_parallel.py

import numpy as np
import pickle
import argparse
import pandas as pd
from collections import Counter
from typing import List, Dict, Optional
import multiprocessing as mp
from functools import partial
from tqdm import tqdm

# ==================== 距离函数（忽略 N） ====================
def p_distance_ignore_N(seq1: str, seq2: str) -> float:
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

def k2p_distance_ignore_N(seq1: str, seq2: str) -> float:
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

# ==================== 分类器类 ====================
class HierarchicalCOIKNNClassifier:
    def __init__(self, reference_db_path: str):
        with open(reference_db_path, 'rb') as f:
            self.db = pickle.load(f)
        self.metric = self.db['metadata']['distance_metric']
        if self.metric == 'p':
            self.dist_func = p_distance_ignore_N
        elif self.metric == 'k2p':
            self.dist_func = k2p_distance_ignore_N
        else:
            raise ValueError(f"Unknown distance metric: {self.metric}")
        self.train_seqs = self.db['sequences']
        self.hierarchy_levels = self.db['metadata']['hierarchy_levels']
        self.level_data = self.db['level_data']
        self.level_labels = {level: self.level_data[level]['labels'] for level in self.hierarchy_levels}
        self.class_names = self.db.get('class_names', {})

    def _distances_to_all(self, query: str) -> np.ndarray:
        dists = [self.dist_func(query, ref) for ref in self.train_seqs]
        dists = np.array(dists)
        dists[np.isnan(dists) | np.isinf(dists)] = 1e6
        return dists

    def predict_one(self, query: str, k: int = 5, confidence_thresh: Optional[float] = None) -> Dict[str, Dict]:
        all_dists = self._distances_to_all(query)
        results = {}
        for level in self.hierarchy_levels:
            labels = self.level_labels[level]
            within_stats = self.level_data[level]['within_stats']
            medoids = self.level_data[level].get('medoid_sequences', {})
            name_map = self.class_names.get(level, {})

            nearest_idx = np.argsort(all_dists)[:k]
            neighbor_labels = [labels[i] for i in nearest_idx]
            neighbor_dists = all_dists[nearest_idx]

            vote_counts = Counter(neighbor_labels)
            pred_id = vote_counts.most_common(1)[0][0] if vote_counts else -1
            top3 = vote_counts.most_common(3)

            dist_nearest = neighbor_dists[0] if len(neighbor_dists) > 0 else np.inf

            stats = within_stats.get(pred_id, {})
            p95 = stats.get('percentiles', {}).get(95, np.nan)
            if np.isnan(p95) or p95 <= 0:
                p95_ratio = np.inf
                conf_level = "Uncertain (no stats)"
            else:
                p95_ratio = dist_nearest / p95
                if p95_ratio <= 0.6:
                    conf_level = "Highly reliable"
                elif p95_ratio <= 0.8:
                    conf_level = "Moderately reliable"
                elif p95_ratio <= 1.0:
                    conf_level = "Potentially reliable"
                else:
                    conf_level = "Uncertain"

            medoid_seq = medoids.get(pred_id)
            dist_medoid = self.dist_func(query, medoid_seq) if medoid_seq is not None else np.nan
            if np.isnan(dist_medoid) or np.isinf(dist_medoid):
                dist_medoid = 1.0

            if confidence_thresh is not None and p95_ratio > confidence_thresh:
                pred_id = -1
                conf_level = "Rejected"

            pred_name = name_map.get(pred_id, f"Unknown_{pred_id}") if pred_id != -1 else "Rejected"

            results[level] = {
                'predicted_id': pred_id,
                'predicted_name': pred_name,
                'distance_to_nearest': dist_nearest,
                'distance_to_medoid': dist_medoid,
                'p95_ratio': p95_ratio,
                'confidence_level': conf_level,
                'top_k_votes': top3,
                'within_stats': stats
            }
        return results

# ==================== 辅助函数 ====================
def read_query_file(file_path: str) -> List[str]:
    with open(file_path) as f:
        return [line.strip().upper() for line in f if line.strip()]

def _predict_wrapper(classifier, query, k, thresh):
    return classifier.predict_one(query, k, thresh)

def predict_batch_parallel(classifier: HierarchicalCOIKNNClassifier,
                           queries: List[str],
                           k: int = 5,
                           confidence_thresh: Optional[float] = None,
                           n_workers: Optional[int] = None) -> List[Dict]:
    if n_workers is None:
        n_workers = mp.cpu_count()
    print(f"Using {n_workers} CPU cores for batch prediction")
    func = partial(_predict_wrapper, classifier, k=k, thresh=confidence_thresh)
    with mp.Pool(processes=n_workers) as pool:
        results = list(tqdm(pool.imap(func, queries), total=len(queries), desc="Predicting"))
    return results

# ==================== 命令行入口 ====================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='COI-based hierarchical kNN classifier (parallel)')
    parser.add_argument('--reference', required=True, help='Path to reference database pickle file')
    parser.add_argument('--query', required=True, help='TXT file with query sequences (one per line)')
    parser.add_argument('--output', default='predictions.csv', help='Output CSV file')
    parser.add_argument('--k', type=int, default=5, help='Number of neighbors for kNN')
    parser.add_argument('--confidence_thresh', type=float, default=None,
                        help='p95_ratio threshold for rejection (e.g., 1.0)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of CPU cores (default: all available)')
    parser.add_argument('--metric', choices=['p', 'k2p'], default=None,
                        help='Distance metric (if not specified, read from reference DB)')
    args = parser.parse_args()

    # 加载分类器
    print("Loading reference database...")
    clf = HierarchicalCOIKNNClassifier(args.reference)
    print(f"Reference DB uses metric: {clf.metric}")
    print(f"Reference DB contains {len(clf.train_seqs)} training sequences")

    # 校验用户指定的 metric 是否与参考库一致
    if args.metric is not None and args.metric != clf.metric:
        print(f"Warning: requested metric '{args.metric}' but reference DB uses '{clf.metric}'. Using DB metric.")

    # 读取查询序列
    queries = read_query_file(args.query)
    print(f"Loaded {len(queries)} query sequences")

    # 并行预测
    results = predict_batch_parallel(clf, queries, k=args.k,
                                     confidence_thresh=args.confidence_thresh,
                                     n_workers=args.workers)

    # 转换为 DataFrame 并保存
    rows = []
    for i, res in enumerate(results):
        for level, info in res.items():
            row = {
                'query_id': i,
                'level': level,
                'predicted_id': info['predicted_id'],
                'predicted_name': info['predicted_name'],
                'confidence_level': info['confidence_level'],
                'p95_ratio': info['p95_ratio'],
                'dist_to_nearest': info['distance_to_nearest'],
                'dist_to_medoid': info['distance_to_medoid'],
                'top_k_votes': str(info['top_k_votes'])
            }
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")

    # 打印示例
    print("\nSample predictions (first 5 queries, species level):")
    sample_df = df[df['level'] == 'species'].head(5)
    for _, row in sample_df.iterrows():
        print(f"  Query {int(row['query_id'])}: {row['predicted_name']} (ID {row['predicted_id']}) - {row['confidence_level']}")



# python 07_knn_single_coi.py \
# --reference /data1/yebin/SnailDist/data_comparison/p-distance_reference.pkl \
# --query /data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/Case_Study_Gastropoda/Seq_Labels_COI_df_SEQUENCE.txt \
# --output /data1/yebin/SnailDist/p-distance_assign_results.csv  \
# --k 10  \
# --confidence_thresh 1.0 \
# --metric p \
# --workers 16


# python 07_knn_single_coi.py \
# --reference /data1/yebin/SnailDist/data_comparison/k2p_reference.pkl \
# --query /data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/Case_Study_Gastropoda/Seq_Labels_COI_df_SEQUENCE.txt \
# --output /data1/yebin/SnailDist/k2p_assign_results.csv  \
# --k 10  \
# --confidence_thresh 1.0 \
# --metric k2p \
# --workers 16


