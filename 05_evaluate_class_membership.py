
#!/usr/bin/env python3
"""
Evaluate how well a set of samples fit into a given taxonomic category (e.g., family Enidae or genus Sinotaia).
Input: COI embedding file (required), COI_MAE embedding file (required), optional other barcode embeddings and index files.
Output: CSV with per-sample distance, confidence, and summary statistics.

python 05_evaluate_class_membership.py \
    --coi_emb /path/to/single_coi.npy \
    --coi_mae_emb /path/to/single_coi_mae.npy \
    --level genus --name "Monacha" \
    --model_path /path/to/model.pt \
    --db_path /path/to/reference_db.pkl \
    --output single_sample.csv

python 05_evaluate_class_membership.py \
    --coi_emb /path/to/coi_batch.npy \
    --coi_mae_emb /path/to/coi_mae_batch.npy \
    --rn16s_emb /path/to/rn16s_batch.npy --rn16s_index /path/to/rn16s_index.txt \
    --level family --name "Enidae" \
    --model_path /path/to/model.pt \
    --db_path /path/to/reference_db.pkl \
    --output batch_results.csv
"""

import argparse
import pickle
import numpy as np
import pandas as pd
import torch
import os
from model import CurriculumDMGHANmae

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==================== Helper functions for data loading ====================

def align_test_data_manual(data_dict, modal_shapes):
    """Align multimodal data based on COI index."""
    base_index = data_dict['coi']['index']
    num_samples = len(base_index)
    aligned = {}
    for modal, shape in modal_shapes.items():
        if modal in data_dict:
            modal_data = data_dict[modal]
            modal_emb = modal_data['embeddings']
            modal_idx = modal_data['index']
            index_map = {idx: i for i, idx in enumerate(modal_idx)}
            aligned_emb = np.zeros((num_samples, *shape))
            for i, coi_idx in enumerate(base_index):
                if coi_idx in index_map:
                    pos = index_map[coi_idx]
                    aligned_emb[i] = modal_emb[pos]
            aligned[modal] = aligned_emb
        else:
            aligned[modal] = np.zeros((num_samples, *shape))
    return aligned

def load_input_data(args, class_counts):
    """
    Load embeddings and labels from command line arguments.
    Returns:
        input_embeds: dict of torch tensors (batch, ...) for each modality
    """
    # COI and COI_MAE are required
    coi_emb = np.load(args.coi_emb)
    coi_mae_emb = np.load(args.coi_mae_emb)
    # If single sample (1D array), convert to 2D (1, dim)
    if coi_emb.ndim == 1:
        coi_emb = coi_emb.reshape(1, -1)
    if coi_mae_emb.ndim == 1:
        coi_mae_emb = coi_mae_emb.reshape(1, -1)
    coi_index = np.arange(coi_emb.shape[0])

    # Prepare data_dict for alignment
    data_dict = {
        'coi': {'embeddings': coi_emb, 'index': coi_index},
        'coi_MAE': {'embeddings': coi_mae_emb, 'index': coi_index}
    }
    # Optional other modalities
    for modal in ['rn16s', 'h3', 'rn18s', 'its1', 'its2']:
        emb_key = f"{modal}_emb"
        idx_key = f"{modal}_index"
        if getattr(args, emb_key, None) is not None:
            emb = np.load(getattr(args, emb_key))
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)
            idx_path = getattr(args, idx_key, None)
            if idx_path and os.path.exists(idx_path):
                idx_df = pd.read_csv(idx_path, sep='\t')
                if 'Index' in idx_df.columns:
                    modal_index = idx_df['Index'].values
                else:
                    modal_index = idx_df.iloc[:,0].values
                data_dict[modal] = {'embeddings': emb, 'index': modal_index}
            else:
                # If no index file, assume order matches COI (not recommended, but fallback)
                data_dict[modal] = {'embeddings': emb, 'index': np.arange(len(emb))}
        elif getattr(args, emb_key, None) is not None:
            # only embedding provided without index -> assume match COI order
            emb = np.load(getattr(args, emb_key))
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)
            data_dict[modal] = {'embeddings': emb, 'index': np.arange(len(emb))}

    # Define modal shapes
    modal_shapes = {
        'coi': (12, 768), 'coi_MAE': (768,),
        'rn16s': (12, 768), 'h3': (12, 768), 'rn18s': (12, 768),
        'its1': (12, 768), 'its2': (12, 768)
    }
    aligned_emb = align_test_data_manual(data_dict, modal_shapes)

    # Build input_embeds dict (for model)
    input_embeds = {modal: torch.FloatTensor(aligned_emb[modal]).to(DEVICE) for modal in modal_shapes if modal in aligned_emb}
    return input_embeds

# ==================== Helper functions for evaluation ====================

def load_reference_db(db_path):
    with open(db_path, 'rb') as f:
        return pickle.load(f)

def load_model(model_path, config, device):
    model = CurriculumDMGHANmae(config, curriculum_stage=config.get('curriculum_stage', 2)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def extract_level_features_from_embeds(model, embeds_dict, level, device):
    """Extract normalized features for a given taxonomic level."""
    modal_shapes = {
        'coi': (12, 768), 'coi_MAE': (768,),
        'rn16s': (12, 768), 'h3': (12, 768), 'rn18s': (12, 768),
        'its1': (12, 768), 'its2': (12, 768)
    }
    batch_size = next(iter(embeds_dict.values())).size(0)
    completed = {}
    for modal, shape in modal_shapes.items():
        if modal in embeds_dict:
            tensor = embeds_dict[modal].to(device)
            # Ensure shape (batch_size, *shape)
            if tensor.dim() == len(shape):
                # No batch dimension, assume single sample
                tensor = tensor.unsqueeze(0).expand(batch_size, *shape)
            elif tensor.dim() == len(shape) + 1 and tensor.size(0) == batch_size:
                pass
            else:
                tensor = tensor.view(batch_size, *shape)
            completed[modal] = tensor
        else:
            completed[modal] = torch.zeros(batch_size, *shape, device=device)
    with torch.no_grad():
        _, level_features = model({'embeds': completed}, return_features=True)
    feat = level_features[level].cpu().numpy()
    # L2 normalization for cosine distance
    norm = np.linalg.norm(feat, axis=1, keepdims=True)
    norm[norm == 0] = 1e-12
    return feat / norm

def get_class_id_from_name(name, level, ref_db):
    name_map = ref_db.get('class_names', {}).get(level, {})
    reverse_map = {v: k for k, v in name_map.items()}
    if name in reverse_map:
        return reverse_map[name]
    lower_name = name.lower()
    for full_name, id_val in reverse_map.items():
        if full_name.lower() == lower_name:
            return id_val
    print(f"Error: '{name}' not found in {level} names.")
    print(f"Available names (first 10): {list(name_map.values())[:10]}")
    return None

def evaluate_samples(embeds_dict, ref_db, model, level, category_name, device):
    class_id = get_class_id_from_name(category_name, level, ref_db)
    if class_id is None:
        raise ValueError(f"Cannot find category '{category_name}' in {level} names.")

    features = extract_level_features_from_embeds(model, embeds_dict, level, device)

    centroids_dict = ref_db['centroids'][level]
    if class_id not in centroids_dict:
        raise ValueError(f"Centroid for {level} ID {class_id} not found.")
    centroid = centroids_dict[class_id]
    centroid_norm = centroid / (np.linalg.norm(centroid) + 1e-12)

    stats = ref_db['within_distances'][level].get(class_id, {})
    mean = stats.get('mean', 1.0)
    p50 = stats.get('percentiles', {}).get(50, 1.0)
    p75 = stats.get('percentiles', {}).get(75, 1.0)
    p90 = stats.get('percentiles', {}).get(90, 1.0)
    p95 = stats.get('percentiles', {}).get(95, 1.0)
    p99 = stats.get('percentiles', {}).get(99, 1.0)
    n_samples = stats.get('n_samples', 0)

    results = []
    for i, feat in enumerate(features):
        dist_centroid = 1 - np.dot(feat, centroid_norm)
        p95_ratio = dist_centroid / p95 if p95 > 0 else np.inf
        if p95_ratio <= 0.6:
            conf_level = "Highly-Reliable"
        elif p95_ratio <= 0.8:
            conf_level = "Reliable"
        elif p95_ratio <= 1.0:
            conf_level = "Potentially-Reliable"
        else:
            conf_level = "Uncertain"
        results.append({
            'sample_idx': i,
            'dist_to_centroid': dist_centroid,
            'p95_ratio': p95_ratio,
            'confidence_level': conf_level,
            'within_mean': mean,
            'within_p50': p50,
            'within_p75': p75,
            'within_p90': p90,
            'within_p95': p95,
            'within_p99': p99,
            'within_n': n_samples,
        })
    return pd.DataFrame(results)

# ==================== Main script ====================

def main():
    parser = argparse.ArgumentParser(description='Evaluate samples against a specific taxonomic category.')
    # Required inputs
    parser.add_argument('--coi_emb', required=True, help='Path to COI embedding numpy file (.npy)')
    parser.add_argument('--coi_mae_emb', required=True, help='Path to COI_MAE embedding numpy file (.npy)')
    parser.add_argument('--level', required=True, choices=['order','family','genus'], help='Taxonomic level to evaluate.')
    parser.add_argument('--name', required=True, help='Scientific name of the category (e.g., "Enidae").')
    parser.add_argument('--model_path', default='/data1/yebin/SnailDist/saved_models/contrastive_model_Indp.pt', required=False, help='Path to trained model weights.')
    parser.add_argument('--db_path', default='/data1/yebin/SnailDist/data/reference_db_final.pkl', required=False, help='Path to reference database pickle.')
    parser.add_argument('--output', default='evaluation_results.csv', help='Output CSV file.')

    # Optional barcode files and index files
    parser.add_argument('--rn16s_emb', help='Path to 16S embedding numpy file')
    parser.add_argument('--rn16s_index', help='Path to 16S index file (tab-separated, with "Index" column)')
    parser.add_argument('--h3_emb', help='Path to H3 embedding numpy file')
    parser.add_argument('--h3_index', help='Path to H3 index file')
    parser.add_argument('--rn18s_emb', help='Path to 18S embedding numpy file')
    parser.add_argument('--rn18s_index', help='Path to 18S index file')
    parser.add_argument('--its1_emb', help='Path to ITS1 embedding numpy file')
    parser.add_argument('--its1_index', help='Path to ITS1 index file')
    parser.add_argument('--its2_emb', help='Path to ITS2 embedding numpy file')
    parser.add_argument('--its2_index', help='Path to ITS2 index file')

    # Model config (optional)
    parser.add_argument('--model_config', default=None, help='Optional: path to model config dict (if not stored in db).')

    args = parser.parse_args()

    # Load reference database and get model config
    print("Loading reference database...")
    ref_db = load_reference_db(args.db_path)

    if args.model_config:
        with open(args.model_config, 'rb') as f:
            config = pickle.load(f)
    else:
        config = ref_db.get('metadata', {}).get('model_config')
        if config is None:
            raise ValueError("Model config not found in reference database and not provided via --model_config.")
    if 'curriculum_stage' not in config:
        config['curriculum_stage'] = 2

    # Load model
    print("Loading model...")
    model = load_model(args.model_path, config, DEVICE)

    # Load input data
    print("Loading input data...")
    class_counts = config['n_classes']
    input_embeds = load_input_data(args, class_counts)

    # Evaluate
    print(f"Evaluating samples against {args.level} {args.name}...")
    df = evaluate_samples(input_embeds, ref_db, model, args.level, args.name, DEVICE)

    # Summary statistics
    total = len(df)
    if total > 0:
        high = np.sum(df['p95_ratio'] <= 0.6)
        moderate = np.sum((df['p95_ratio'] > 0.6) & (df['p95_ratio'] <= 0.8))
        potential = np.sum((df['p95_ratio'] > 0.8) & (df['p95_ratio'] <= 1.0))
        uncertain = np.sum(df['p95_ratio'] > 1.0)
        avg_p95 = df['p95_ratio'].mean()
        median_p95 = df['p95_ratio'].median()
        std_p95 = df['p95_ratio'].std()
    else:
        high = moderate = potential = uncertain = 0
        avg_p95 = median_p95 = std_p95 = np.nan

    print("\n" + "="*60)
    print(f"Summary for category: {args.name} ({args.level})")
    print("="*60)
    print(f"Total samples: {total}")
    if total > 0:
        print(f"  Highly-Reliable (p95_ratio ≤ 0.6):   {high} ({high/total*100:.1f}%)")
        print(f"  Reliable (0.6 < ratio ≤ 0.8):        {moderate} ({moderate/total*100:.1f}%)")
        print(f"  Potentially-Reliable (0.8 < ratio ≤ 1.0): {potential} ({potential/total*100:.1f}%)")
        print(f"  Uncertain (ratio > 1.0):             {uncertain} ({uncertain/total*100:.1f}%)")
        print(f"Average p95_ratio: {avg_p95:.3f} ± {std_p95:.3f} (median: {median_p95:.3f})")
    else:
        print("No samples to evaluate.")
    print("="*60)
    print(f"Detailed results saved to {args.output}")

    df.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()

