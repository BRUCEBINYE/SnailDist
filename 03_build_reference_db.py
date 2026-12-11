
import numpy as np
import torch
import pickle
import os
import random
from torch.utils.data import DataLoader
from scipy.spatial.distance import pdist
from sklearn.metrics.pairwise import pairwise_distances

# ==================== Configuration ====================
# Please modify according to the actual paths
FINAL_MODEL_PATH = "/data1/yebin/SnailDist_v1/saved_models/contrastive_model_Indp.pt"
MERGED_DATA_PATH = "/data1/yebin/SnailDist/data/TrainValTestIndptest_data_SnailBaLLsp.pt"
OUTPUT_DB_PATH = "/data1/yebin/SnailDist_v1/data/reference_db_final.pkl"

# Model configuration (consistent with training)
MODEL_CONFIG = {
    "embed_dim": 768,
    "seq_len": 12,
    "n_classes": [2, 24, 103, 354, 2753, 11295],
    "mamba_config": {"d_model": 256, "dropout": 0.1},
    "learning_rate": 0.0001,
    "weight_decay": 0.01,
    "loss_weights": [1.2, 1.0, 0.8, 0.6, 0.4, 0.2],
    "batch_size": 64,
    "attention_heads": 32,
    "curriculum_stage": 2,
}

DEVICE = torch.device("cuda:0")

# Distance computation parameters
DISTANCE = 'cosine'           # Both within-class distances and centroid distances use cosine
MAX_PAIRS_PER_GROUP = 5000    # Maximum number of sampled pairs for within-class distances per class
MIN_SAMPLES_FOR_STATS = 2     # Minimum number of samples required to compute within-class distances

# ==================== Helper functions ====================

def compute_within_group_distances(features, labels, group_name,
                                   max_pairs=MAX_PAIRS_PER_GROUP,
                                   min_samples=MIN_SAMPLES_FOR_STATS):
    """
    Compute the within-class distance distribution, centroid, and diagonal covariance for each class.
    Returns: (results_dict, centroids_dict, covariances_dict)
    """
    unique_classes = np.unique(labels)
    results = {}
    centroids = {}
    covariances = {}

    # Normalize features (for cosine distance)
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    norm[norm == 0] = 1e-12
    features_normed = features / norm
    def dist_func(x, y):
        return 1 - np.dot(x, y)

    for cls in unique_classes:
        mask = (labels == cls)
        cls_features = features[mask]                # Original features
        cls_features_normed = features_normed[mask]  # Normalized features
        n = cls_features.shape[0]

        # Centroid (original features)
        centroid = np.mean(cls_features, axis=0)
        centroids[int(cls)] = centroid

        # Diagonal covariance (original features)
        if n > 1:
            var = np.var(cls_features, axis=0) + 1e-6
            covariances[int(cls)] = var
        else:
            covariances[int(cls)] = None   # Fill with global variance later

        # Within-class distances
        if n < min_samples:
            results[int(cls)] = {'n_samples': n, 'n_pairs_used': 0,
                                 'mean': np.nan, 'std': np.nan,
                                 'percentiles': {}}
            continue

        total_pairs = n * (n-1) // 2
        if max_pairs is not None and total_pairs > max_pairs:
            # Random sampling
            pairs = set()
            while len(pairs) < max_pairs:
                i = random.randint(0, n-1)
                j = random.randint(0, n-1)
                if i < j:
                    pairs.add((i, j))
            dists = [dist_func(cls_features_normed[i], cls_features_normed[j]) for i, j in pairs]
            dists = np.array(dists)
        else:
            dists = []
            for i in range(n):
                for j in range(i+1, n):
                    dists.append(dist_func(cls_features_normed[i], cls_features_normed[j]))
            dists = np.array(dists)

        results[int(cls)] = {
            'n_samples': n,
            'n_pairs_used': len(dists),
            'mean': np.mean(dists),
            'std': np.std(dists),
            'percentiles': {
                50: np.percentile(dists, 50),
                75: np.percentile(dists, 75),
                90: np.percentile(dists, 90),
                95: np.percentile(dists, 95),
                99: np.percentile(dists, 99),
            }
        }
        print(f"{group_name} {cls}: n={n}, mean={results[cls]['mean']:.4f}, "
              f"P95={results[cls]['percentiles'][95]:.4f}, pairs_used={len(dists)}")

    return results, centroids, covariances

def compute_global_centroid_distances(features, labels, distance='cosine'):
    """Pairwise distances between centroids of all classes"""
    unique_classes = np.unique(labels)
    centroids = []
    for cls in unique_classes:
        mask = (labels == cls)
        centroid = np.mean(features[mask], axis=0)
        centroids.append(centroid)
    centroids = np.array(centroids)
    if distance == 'cosine':
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        centroids = centroids / norms
        dists = pdist(centroids, metric='cosine')
    else:
        dists = pdist(centroids, metric='euclidean')
    return {
        'n_classes': len(unique_classes),
        'n_pairs': len(dists),
        'mean': np.mean(dists),
        'std': np.std(dists),
        'percentiles': {
            25: np.percentile(dists, 25),
            50: np.percentile(dists, 50),
            75: np.percentile(dists, 75),
            90: np.percentile(dists, 90),
            95: np.percentile(dists, 95),
            99: np.percentile(dists, 99),
        }
    }

def compute_grouped_centroid_distances(features, labels, group_labels, distance='cosine'):
    """
    Group by a higher level and compute centroid distances between classes within each group.
    Returns: (grouped_results, global_stats)
    """
    unique_groups = np.unique(group_labels)
    grouped_results = {}
    all_distances = []
    for grp in unique_groups:
        mask = (group_labels == grp)
        grp_features = features[mask]
        grp_labels = labels[mask]
        unique_in_group = np.unique(grp_labels)
        if len(unique_in_group) < 2:
            continue
        centroids = []
        for cls in unique_in_group:
            cls_mask = (grp_labels == cls)
            centroid = np.mean(grp_features[cls_mask], axis=0)
            centroids.append(centroid)
        centroids = np.array(centroids)
        if distance == 'cosine':
            norms = np.linalg.norm(centroids, axis=1, keepdims=True)
            norms[norms == 0] = 1e-12
            centroids = centroids / norms
            dists = pdist(centroids, metric='cosine')
        else:
            dists = pdist(centroids, metric='euclidean')
        grouped_results[int(grp)] = {
            'n_classes': len(unique_in_group),
            'n_pairs': len(dists),
            'mean': np.mean(dists),
            'std': np.std(dists),
            'percentiles': {
                25: np.percentile(dists, 25),
                50: np.percentile(dists, 50),
                75: np.percentile(dists, 75),
                90: np.percentile(dists, 90),
                95: np.percentile(dists, 95),
                99: np.percentile(dists, 99),
            }
        }
        all_distances.extend(dists)
    if all_distances:
        all_dists = np.array(all_distances)
        global_stats = {
            'n_pairs': len(all_dists),
            'mean': np.mean(all_dists),
            'std': np.std(all_dists),
            'percentiles': {
                25: np.percentile(all_dists, 25),
                50: np.percentile(all_dists, 50),
                75: np.percentile(all_dists, 75),
                90: np.percentile(all_dists, 90),
                95: np.percentile(all_dists, 95),
                99: np.percentile(all_dists, 99),
            }
        }
    else:
        global_stats = None
    return grouped_results, global_stats

def fill_missing_covariances(cov_dict, all_features):
    """Replace None covariances with the global variance"""
    global_var = np.var(all_features, axis=0) + 1e-6
    for cls, var in cov_dict.items():
        if var is None:
            cov_dict[cls] = global_var
    return cov_dict

def load_name_mapping(label_file, level, id_col, name_col):
    """Load the mapping from class IDs to scientific names from the label file"""
    import pandas as pd
    df = pd.read_csv(label_file, sep='\t')
    mapping = {}
    for _, row in df.iterrows():
        if pd.notna(row[id_col]) and pd.notna(row[name_col]):
            mapping[int(row[id_col])] = row[name_col]
    return mapping

# ==================== 1. Load model and data ====================
print("Loading final model...")
from model import CurriculumDMGHANmae
model = CurriculumDMGHANmae(MODEL_CONFIG, curriculum_stage=MODEL_CONFIG['curriculum_stage']).to(DEVICE)
model.load_state_dict(torch.load(FINAL_MODEL_PATH, map_location=DEVICE))
model.eval()

print("Loading merged data...")
merged_data = torch.load(MERGED_DATA_PATH)
print(f"Total samples: {len(merged_data['coi'])}")

# Extract class name mapping (if present)
class_names = merged_data.get('class_names', {})
if not class_names:
    print("Warning: 'class_names' not found in merged_data. Predictions will output numeric IDs only.")
else:
    for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']:
        if level in class_names:
            print(f"{level}: loaded {len(class_names[level])} name mappings")

# ==================== 2. Extract features for all samples ====================
from dataset import MultiModalCOIDataset
full_dataset = MultiModalCOIDataset(
    embeddings_dict={
        'coi': merged_data['coi'],
        'coi_MAE': merged_data.get('coi_MAE', torch.zeros_like(merged_data['coi'][:,0,:])),
        'rn16s': merged_data['rn16s'],
        'h3': merged_data['h3'],
        'rn18s': merged_data['rn18s'],
        'its1': merged_data['its1'],
        'its2': merged_data['its2'],
    },
    labels=merged_data['labels']
)

def collate_fn(batch):
    embeds = {}
    for modal in batch[0]['embeds'].keys():
        embeds[modal] = torch.stack([item['embeds'][modal] for item in batch])
    labels = {}
    for level in batch[0]['labels'].keys():
        labels[level] = torch.stack([torch.tensor(item['labels'][level]) for item in batch])
    return {'embeds': embeds, 'labels': labels}

loader = DataLoader(full_dataset, batch_size=64, collate_fn=collate_fn, shuffle=False, pin_memory=True)

feat_dict = {'subclass': [], 'order': [], 'superfamily': [], 'family': [], 'genus': [], 'species': []}
label_dict = {'subclass': [], 'order': [], 'superfamily': [], 'family': [], 'genus': [], 'species': []}

print("Extracting features for all samples...")
with torch.no_grad():
    for batch_idx, batch in enumerate(loader):
        inputs = {'embeds': {k: v.to(DEVICE) for k, v in batch['embeds'].items()}}
        _, level_features = model(inputs, return_features=True)
        for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']:
            if level in level_features:
                feat_dict[level].append(level_features[level].cpu().numpy())
                label_dict[level].append(batch['labels'][level].cpu().numpy())
        if (batch_idx+1) % 50 == 0:
            print(f"Processed {batch_idx+1} batches")

# Merge
for level in feat_dict:
    feat_dict[level] = np.concatenate(feat_dict[level], axis=0)
    label_dict[level] = np.concatenate(label_dict[level], axis=0)
    print(f"{level}: features shape {feat_dict[level].shape}, labels shape {label_dict[level].shape}")

# ==================== 3. Compute statistics ====================
print("\n=== Computing within-group distances, centroids, covariances ===")
within_results = {}
centroids = {}
covariances = {}
for level, feats, lbls in [('subclass', feat_dict['subclass'], label_dict['subclass']),
                            ('order', feat_dict['order'], label_dict['order']),
                            ('superfamily', feat_dict['superfamily'], label_dict['superfamily']),
                            ('family', feat_dict['family'], label_dict['family']),
                            ('genus', feat_dict['genus'], label_dict['genus']),
                            ('species', feat_dict['species'], label_dict['species'])]:
    print(f"\n--- {level} ---")
    res, cent, cov = compute_within_group_distances(feats, lbls, level)
    within_results[level] = res
    centroids[level] = cent
    covariances[level] = cov

# Fill missing covariances
print("\nFilling missing covariances with global variance...")
all_features = np.vstack([feat_dict['subclass'], feat_dict['order'], feat_dict['superfamily'], feat_dict['family'], feat_dict['genus'], feat_dict['species']])
for level in covariances:
    covariances[level] = fill_missing_covariances(covariances[level], all_features)

print("\n=== Computing global centroid distances ===")
global_centroid = {}
for level, feats, lbls in [('subclass', feat_dict['subclass'], label_dict['subclass']),
                            ('order', feat_dict['order'], label_dict['order']),
                            ('superfamily', feat_dict['superfamily'], label_dict['superfamily']),
                            ('family', feat_dict['family'], label_dict['family']),
                            ('genus', feat_dict['genus'], label_dict['genus']),
                            ('species', feat_dict['species'], label_dict['species'])]:
    global_centroid[level] = compute_global_centroid_distances(feats, lbls, distance=DISTANCE)

# Grouped centroid distances (requires higher-level labels)
# Assume merged_data labels contain family and order labels for each sample (used for grouping)
# Here we extract them from merged_data labels (original label order: subclass, order, superfamily, family, genus, species)
# Therefore, family labels correspond to index 3, and order labels correspond to index 1
species_labels_all = merged_data['labels'][5].numpy()   # species label of each sample
genus_labels_all = merged_data['labels'][4].numpy()   # genus label of each sample
family_labels_all = merged_data['labels'][3].numpy()   # family label of each sample
superfamily_labels_all = merged_data['labels'][2].numpy()    # superfamily label of each sample
order_labels_all = merged_data['labels'][1].numpy()    # order label of each sample
subclass_labels_all = merged_data['labels'][0].numpy()    # subclass label of each sample

print("\n=== Computing grouped centroid distances (species by genus) ===")
grouped_species, global_species_stats = compute_grouped_centroid_distances(
    feat_dict['species'], label_dict['species'], genus_labels_all, distance=DISTANCE)

print("\n=== Computing grouped centroid distances (genus by family) ===")
grouped_genus, global_genus_stats = compute_grouped_centroid_distances(
    feat_dict['genus'], label_dict['genus'], family_labels_all, distance=DISTANCE)

print("\n=== Computing grouped centroid distances (family by superfamily) ===")
grouped_family, global_family_stats = compute_grouped_centroid_distances(
    feat_dict['family'], label_dict['family'], superfamily_labels_all, distance=DISTANCE)

print("\n=== Computing grouped centroid distances (superfamily by order) ===")
grouped_superfamily, global_superfamily_stats = compute_grouped_centroid_distances(
    feat_dict['superfamily'], label_dict['superfamily'], order_labels_all, distance=DISTANCE)

print("\n=== Computing grouped centroid distances (order by subclass) ===")
grouped_order, global_order_stats = compute_grouped_centroid_distances(
    feat_dict['order'], label_dict['order'], subclass_labels_all, distance=DISTANCE)

# ==================== 4. Save reference database ====================
reference_db = {
    'metadata': {
        'description': 'Final reference database for gastropod taxonomic decision support',
        'distance_metric': DISTANCE,
        'feature_dim': 256,
        'n_samples': len(feat_dict['subclass']),
        'n_subclass': len(np.unique(label_dict['subclass'])),
        'n_order': len(np.unique(label_dict['order'])),
        'n_superfamily': len(np.unique(label_dict['superfamily'])),
        'n_family': len(np.unique(label_dict['family'])),
        'n_genus': len(np.unique(label_dict['genus'])),
        'n_species': len(np.unique(label_dict['species'])),
        'model_config': MODEL_CONFIG,
    },
    'within_distances': within_results,
    'centroids': centroids,
    'covariances': covariances,
    'global_centroid_distances': global_centroid,
    'grouped_centroid_distances': {
        'genus_grouped_species': {
            'by_genus': grouped_species,
            'global_within_genus_stats': global_species_stats
        },
        'family_grouped_genus': {
            'by_family': grouped_genus,
            'global_within_family_stats': global_genus_stats
        },
        'superfamily_grouped_family': {
            'by_superfamily': grouped_family,
            'global_within_superfamily_stats': global_family_stats
        },
        'order_grouped_superfamily': {
            'by_order': grouped_superfamily,
            'global_within_order_stats': global_superfamily_stats
        },
        'subclass_grouped_order': {
            'by_subclass': grouped_order,
            'global_within_subclass_stats': global_order_stats
        }
    },
    'training_features': {
        'subclass': {'features': feat_dict['subclass'], 'labels': label_dict['subclass']},
        'order': {'features': feat_dict['order'], 'labels': label_dict['order']},
        'superfamily': {'features': feat_dict['superfamily'], 'labels': label_dict['superfamily']},
        'family': {'features': feat_dict['family'], 'labels': label_dict['family']},
        'genus': {'features': feat_dict['genus'], 'labels': label_dict['genus']},
        'species': {'features': feat_dict['species'], 'labels': label_dict['species']},
    },
    'class_names': class_names,   # Obtained directly from merged_data
}

print(f"\nSaving reference database to {OUTPUT_DB_PATH}...")
with open(OUTPUT_DB_PATH, 'wb') as f:
    pickle.dump(reference_db, f)

print("Database built successfully.")
