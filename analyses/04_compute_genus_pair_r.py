
#!/usr/bin/env python3
"""
compute_genus_pair_r.py

计算给定属对的 r 值，公式为：r = centroid_distance / max(within_p95_i, within_p95_j)
其中 centroid_distance 为余弦距离，within_p95 为属内距离的第95百分位数。

输入文件格式（CSV，至少包含两列）：
    - 通过属ID：    col1=genus_id_1, col2=genus_id_2
    - 通过属名称：  col1=genus_name_1, col2=genus_name_2
通过 --id_type 指定。

输出：添加三列：centroid_distance, p95_1, p95_2, max_p95, r_value。
"""

import pickle
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import normalize

def parse_args():
    parser = argparse.ArgumentParser(description="Compute r values for given genus pairs from reference database")
    parser.add_argument("--reference_db", required=True,
                        help="Path to reference_db_final_with_optimized.pkl")
    parser.add_argument("--input_csv", required=True,
                        help="CSV file with genus pairs (two columns)")
    parser.add_argument("--col1", required=True,
                        help="Name of first column (genus IDs or names)")
    parser.add_argument("--col2", required=True,
                        help="Name of second column (genus IDs or names)")
    parser.add_argument("--id_type", choices=["id", "name"], default="id",
                        help="Whether the input columns contain genus IDs (int) or names (str). Default: id")
    parser.add_argument("--output_csv", default="genus_pairs_with_r.csv",
                        help="Output CSV file with added columns")
    return parser.parse_args()

def load_reference_db(db_path):
    with open(db_path, 'rb') as f:
        db = pickle.load(f)
    # 提取属层级数据
    centroids = db['centroids']['genus']          # dict id -> vector (未归一化)
    within_stats = db['within_distances']['genus'] # dict id -> {'percentiles': {95: val}}
    class_names = db['class_names']['genus']       # dict id -> name
    # 构建 ID → name 和 name → ID 映射
    id_to_name = {cid: class_names.get(cid, f"Unknown_{cid}") for cid in centroids}
    name_to_id = {name: cid for cid, name in id_to_name.items()}
    # 提取每个属的 P95，缺失时使用默认值 0.05
    p95_dict = {}
    for cid in centroids:
        stats = within_stats.get(cid, {})
        p95 = stats.get('percentiles', {}).get(95, 0.05)
        p95_dict[cid] = p95
    # 归一化质心（余弦距离需要）
    centroid_ids = list(centroids.keys())
    centroid_matrix = np.array([centroids[cid] for cid in centroid_ids])
    centroid_matrix_norm = normalize(centroid_matrix, norm='l2')
    id_to_idx = {cid: i for i, cid in enumerate(centroid_ids)}
    idx_to_id = {i: cid for i, cid in enumerate(centroid_ids)}
    centroids_norm = {cid: centroid_matrix_norm[id_to_idx[cid]] for cid in centroid_ids}
    return id_to_name, name_to_id, p95_dict, centroids_norm, id_to_idx

def compute_centroid_distance(cent1, cent2):
    """余弦距离 = 1 - 点积（已归一化）"""
    return 1 - np.dot(cent1, cent2)

def process_pairs(df, col1, col2, id_type, id_to_name, name_to_id, p95_dict, centroids_norm, id_to_idx):
    rows = []
    for idx, row in df.iterrows():
        val1 = row[col1]
        val2 = row[col2]
        if id_type == "name":
            gid1 = name_to_id.get(val1)
            gid2 = name_to_id.get(val2)
            if gid1 is None:
                print(f"Warning: genus name '{val1}' not found in reference DB, skipping pair.")
                continue
            if gid2 is None:
                print(f"Warning: genus name '{val2}' not found in reference DB, skipping pair.")
                continue
        else:  # id_type == "id"
            gid1 = int(val1)
            gid2 = int(val2)
            if gid1 not in id_to_name:
                print(f"Warning: genus ID {gid1} not found in reference DB, skipping pair.")
                continue
            if gid2 not in id_to_name:
                print(f"Warning: genus ID {gid2} not found in reference DB, skipping pair.")
                continue
        # 获取距离
        cent1 = centroids_norm.get(gid1)
        cent2 = centroids_norm.get(gid2)
        if cent1 is None or cent2 is None:
            print(f"Warning: centroid missing for {gid1} or {gid2}, skipping.")
            continue
        centroid_dist = compute_centroid_distance(cent1, cent2)
        p95_1 = p95_dict.get(gid1, 0.05)
        p95_2 = p95_dict.get(gid2, 0.05)
        max_p95 = max(p95_1, p95_2)
        r = centroid_dist / max_p95 if max_p95 > 0 else np.inf
        rows.append({
            col1: val1,
            col2: val2,
            'genus_id_1': gid1,
            'genus_id_2': gid2,
            'genus_name_1': id_to_name.get(gid1, 'Unknown'),
            'genus_name_2': id_to_name.get(gid2, 'Unknown'),
            'centroid_distance': centroid_dist,
            'p95_1': p95_1,
            'p95_2': p95_2,
            'max_p95': max_p95,
            'r_value': r
        })
    return pd.DataFrame(rows)

def main():
    args = parse_args()
    # 加载参考库
    print("Loading reference database...")
    id_to_name, name_to_id, p95_dict, centroids_norm, id_to_idx = load_reference_db(args.reference_db)
    # 读取输入属对列表
    print(f"Reading input CSV: {args.input_csv}")
    df_input = pd.read_csv(args.input_csv)
    required_cols = [args.col1, args.col2]
    for col in required_cols:
        if col not in df_input.columns:
            raise ValueError(f"Column '{col}' not found in input CSV")
    print(f"Processing {len(df_input)} genus pairs...")
    df_output = process_pairs(df_input, args.col1, args.col2, args.id_type,
                               id_to_name, name_to_id, p95_dict, centroids_norm, id_to_idx)
    # 保存结果
    df_output.to_csv(args.output_csv, index=False)
    print(f"Results saved to {args.output_csv}")
    # 打印统计
    if len(df_output) > 0:
        print(f"Successfully processed {len(df_output)} pairs.")
        print(f"r_value range: [{df_output['r_value'].min():.4f}, {df_output['r_value'].max():.4f}]")
    else:
        print("No valid pairs processed.")

if __name__ == "__main__":
    main()


#python compute_genus_pair_r.py \
#    --reference_db /data1/yebin/SnailDist/data/reference_db_final_with_optimized.pkl \
#    --input_csv genus_pairs.csv \
#    --col1 genus1_name \
#    --col2 genus2_name \
#    --id_type name \
#    --output_csv genus_pairs_with_r.csv


