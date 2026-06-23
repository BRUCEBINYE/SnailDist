
import numpy as np
import pandas as pd
import pickle
import random
import argparse
from typing import List, Tuple
import multiprocessing as mp
from tqdm import tqdm

# ==================== 距离函数 ====================
def p_distance(seq1: str, seq2: str) -> float:
    """p-distance，忽略 N（如果出现）"""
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
    """K2P distance，忽略 N（如果出现）"""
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
def compute_pairwise_distances(sequences, dist_func, max_pairs=None):
    n = len(sequences)
    total_pairs = n * (n - 1) // 2
    if max_pairs is None or total_pairs <= max_pairs:
        dists = []
        pairs = []
        for i in range(n):
            for j in range(i+1, n):
                d = dist_func(sequences[i], sequences[j])
                dists.append(d)
                pairs.append((i, j))
        return np.array(dists), pairs
    else:
        pairs = set()
        while len(pairs) < max_pairs:
            i, j = random.randint(0, n-1), random.randint(0, n-1)
            if i < j:
                pairs.add((i, j))
        dists = [dist_func(sequences[i], sequences[j]) for i, j in pairs]
        return np.array(dists), list(pairs)

def find_medoid(sequences, dist_func):
    n = len(sequences)
    if n == 1:
        return 0, sequences[0]
    if n <= 500:
        dist_mat = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                d = dist_func(sequences[i], sequences[j])
                if np.isnan(d) or np.isinf(d):
                    d = 1e6
                dist_mat[i, j] = d
                dist_mat[j, i] = d
        sum_dists = np.sum(dist_mat, axis=0)
        medoid_idx = np.argmin(sum_dists)
        return medoid_idx, sequences[medoid_idx]
    else:
        sample_size = min(500, n)
        indices = random.sample(range(n), sample_size)
        sample_seqs = [sequences[i] for i in indices]
        dist_mat = np.zeros((sample_size, sample_size))
        for i in range(sample_size):
            for j in range(i+1, sample_size):
                d = dist_func(sample_seqs[i], sample_seqs[j])
                if np.isnan(d) or np.isinf(d):
                    d = 1e6
                dist_mat[i, j] = d
                dist_mat[j, i] = d
        sum_dists = np.sum(dist_mat, axis=0)
        medoid_in_sample = np.argmin(sum_dists)
        medoid_seq = sample_seqs[medoid_in_sample]
        for idx, seq in enumerate(sequences):
            if seq == medoid_seq:
                return idx, medoid_seq
        return indices[medoid_in_sample], medoid_seq

def read_fasta_simple(file_path: str) -> List[str]:
    with open(file_path) as f:
        return [line.strip().upper() for line in f if line.strip()]

# ==================== 单类别处理函数 ====================
def process_class(args):
    cls, idx_list, sequences, dist_func, max_pairs, min_samples = args
    n = len(idx_list)
    # 后备中心：取该类第一个样本（如果存在）
    default_medoid = sequences[idx_list[0]] if n > 0 else None

    if n < min_samples:
        # 样本不足，仍提供中心序列（第一个样本）
        stats = {
            'n_samples': n,
            'mean': np.nan,
            'std': np.nan,
            'percentiles': {},
            'medoid_seq': default_medoid
        }
        return cls, stats

    class_seqs = [sequences[i] for i in idx_list]
    dists, _ = compute_pairwise_distances(class_seqs, dist_func, max_pairs=max_pairs)
    # 过滤无效距离
    dists = dists[~np.isnan(dists) & ~np.isinf(dists)]
    if len(dists) == 0:
        # 无法计算有效内部距离，使用第一个样本作为中心
        stats = {
            'n_samples': n,
            'mean': np.nan,
            'std': np.nan,
            'percentiles': {},
            'medoid_seq': default_medoid
        }
        return cls, stats

    medoid_idx, medoid_seq = find_medoid(class_seqs, dist_func)
    stats = {
        'n_samples': n,
        'mean': np.mean(dists),
        'std': np.std(dists),
        'percentiles': {
            50: np.percentile(dists, 50),
            75: np.percentile(dists, 75),
            90: np.percentile(dists, 90),
            95: np.percentile(dists, 95),
            99: np.percentile(dists, 99),
        },
        'medoid_seq': medoid_seq
    }
    return cls, stats

# ==================== 主函数 ====================
def build_reference_parallel(train_fasta, label_file, output_db,
                            distance_metric='p',
                            max_pairs_by_level=None,
                            min_samples=2,
                            n_workers=None):
    if n_workers is None:
        n_workers = mp.cpu_count()
    print(f"Using {n_workers} CPU cores")

    # 选择距离函数
    if distance_metric == 'p':
        dist_func = p_distance
    elif distance_metric == 'k2p':
        dist_func = k2p_distance
    else:
        raise ValueError("distance_metric must be 'p' or 'k2p'")
    print(f"Using distance metric: {distance_metric} (ignoring N)")

    # 默认分层采样对数
    if max_pairs_by_level is None:
        max_pairs_by_level = {
            'subclass': 2000,
            'order': 3000,
            'superfamily': 4000,
            'family': 5000,
            'genus': 5000,
            'species': 5000
        }

    # 加载序列
    sequences = read_fasta_simple(train_fasta)
    print(f"Loaded {len(sequences)} sequences")

    # 加载标签
    label_df = pd.read_csv(label_file, sep='\t')
    # 检查列数
    if label_df.shape[1] != 12:
        raise ValueError("Label file must have exactly 12 columns (6 names + 6 IDs)")
    name_cols = ['Subclass', 'Order', 'Superfamily', 'Family', 'Genus', 'Species']
    id_cols = ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
    hierarchy_levels = ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']

    # 确保列存在（大小写可能不同，这里统一转换为小写或保持原样，实际按文件为准）
    # 简化：直接使用前6列作为名称，后6列作为编号
    name_df = label_df.iloc[:, :6]
    id_df = label_df.iloc[:, 6:]

    # 构建每个层级的名称映射（ID -> 名称）
    class_names = {}
    for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
        id_col = id_df.iloc[:, i]
        name_col = name_df.iloc[:, i]
        mapping = {}
        for idx, name in zip(id_col, name_col):
            if pd.notna(idx) and pd.notna(name):
                mapping[int(idx)] = str(name).strip()
        class_names[level] = mapping

    # 提取每个样本的层级编号标签（用于后续距离统计）
    labels_by_level = {level: [] for level in hierarchy_levels}
    for i in range(len(label_df)):
        for j, level in enumerate(hierarchy_levels):
            val = id_df.iloc[i, j]
            labels_by_level[level].append(int(val) if pd.notna(val) else -1)
    
    n_samples = len(sequences)
    for level in hierarchy_levels:
        assert len(labels_by_level[level]) == n_samples, f"Mismatch for {level}"

    reference_db = {
        'metadata': {
            'distance_metric': distance_metric,
            'n_sequences': n_samples,
            'hierarchy_levels': hierarchy_levels,
        },
        'sequences': sequences,
        'level_data': {},
        'class_names': class_names
    }

    for level in hierarchy_levels:
        print(f"\nProcessing level: {level}")
        max_pairs = max_pairs_by_level.get(level, 5000)
        print(f"  max_pairs = {max_pairs}")

        labels = labels_by_level[level]
        unique_classes = sorted(set(labels))
        class_indices = {cls: [] for cls in unique_classes}
        for i, lab in enumerate(labels):
            class_indices[lab].append(i)

        tasks = []
        for cls, idx_list in class_indices.items():
            tasks.append((cls, idx_list, sequences, dist_func, max_pairs, min_samples))

        # 使用进程池并行，并显示进度条
        with mp.Pool(processes=n_workers) as pool:
            # imap_unordered 返回一个迭代器，可实时获取结果
            results_iter = pool.imap_unordered(process_class, tasks)
            results = []
            for res in tqdm(results_iter, total=len(tasks), desc=f"  Processing {level} classes"):
                results.append(res)

        # 收集结果
        within_stats = {}
        medoid_sequences = {}
        for cls, stats in results:
            within_stats[cls] = stats
            if stats['medoid_seq'] is not None:
                medoid_sequences[cls] = stats['medoid_seq']

        reference_db['level_data'][level] = {
            'labels': labels,
            'unique_classes': unique_classes,
            'within_stats': within_stats,
            'medoid_sequences': medoid_sequences,
        }
        print(f"  Completed {len(unique_classes)} classes")

    with open(output_db, 'wb') as f:
        pickle.dump(reference_db, f)
    print(f"\nReference database saved to {output_db}")

# ==================== 命令行入口 ====================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build hierarchical COI reference database')
    parser.add_argument('--fasta', required=True, help='COI FASTA file (one sequence per line)')
    parser.add_argument('--labels', required=True, help='TSV file with columns: species,genus,family,superfamily,order,subclass')
    parser.add_argument('--output', required=True, help='Output pickle file')
    parser.add_argument('--metric', choices=['p', 'k2p'], default='p', help='Distance metric')
    parser.add_argument('--workers', type=int, default=None, help='Number of CPU workers')
    parser.add_argument('--subclass_pairs', type=int, default=5000)
    parser.add_argument('--order_pairs', type=int, default=5000)
    parser.add_argument('--superfamily_pairs', type=int, default=5000)
    parser.add_argument('--family_pairs', type=int, default=5000)
    parser.add_argument('--genus_pairs', type=int, default=5000)
    parser.add_argument('--species_pairs', type=int, default=5000)
    parser.add_argument('--min_samples', type=int, default=2)

    args = parser.parse_args()

    max_pairs_by_level = {
        'subclass': args.subclass_pairs,
        'order': args.order_pairs,
        'superfamily': args.superfamily_pairs,
        'family': args.family_pairs,
        'genus': args.genus_pairs,
        'species': args.species_pairs,
    }

    build_reference_parallel(args.fasta, args.labels, args.output,
                             distance_metric=args.metric,
                             max_pairs_by_level=max_pairs_by_level,
                             min_samples=args.min_samples,
                             n_workers=args.workers)






# python 07_build_coi_distance_refdb.py \
# --fasta '/data1/yebin/SnailDist/data_comparison/seuqneces_Real79723_Gastropoda_SnailBaLLsp_TrainValTestIndptest.fasta' \
# --labels '/data1/yebin/SnailDist/data_comparison/labels_Real79723_Gastropoda_SnailBaLLsp_TrainValTestIndptest.txt' \
# --output "/data1/yebin/SnailDist/data_comparison/k2p_reference.pkl" \
# --metric k2p \
# --workers 16