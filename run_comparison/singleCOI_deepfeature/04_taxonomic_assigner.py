
import argparse
import numpy as np
import pandas as pd
import torch
import pickle
import os
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict, Counter

MODEL_PATH = "/data1/yebin/SnailDist/run_comparison/singleCOI_deepfeature/contrastive_model_Indp_onlyCOI.pt"
REF_DB_PATH = "/data1/yebin/SnailDist/run_comparison/singleCOI_deepfeature/reference_db_final_onlyCOI.pkl"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

BASE_CONFIG = {
    "embed_dim": 768,
    "seq_len": 12,
    "n_classes": [2, 24, 103, 354, 2753, 11295],
    "mamba_config": {"d_model": 256, "dropout": 0.1},
    "epochs": 50,
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "loss_weights": [1.2, 1.0, 0.8, 0.6, 0.4, 0.2],
    "batch_size": 64,
    "attention_heads": 32,
    "curriculum_stage": 2,
}

def load_test_labels(label_path, class_counts):
    if not label_path or not os.path.exists(label_path):
        raise FileNotFoundError(f"Label file {label_path} not found.")
    dfl = pd.read_csv(label_path, sep="\t", dtype='str')
    labels = dfl[['subclass', 'order', 'superfamily', 'family', 'genus', 'species']]
    labels = labels.fillna(str(-1))
    label_arrays = []
    for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
        try:
            level_labels = labels[level].astype(int).values
        except ValueError:
            valid_labels = []
            for val in labels[level]:
                try:
                    valid_labels.append(int(val))
                except ValueError:
                    valid_labels.append(-1)
            level_labels = np.array(valid_labels)
        max_label = class_counts[i] - 1
        level_labels[(level_labels < 0) | (level_labels > max_label)] = -1
        label_arrays.append(level_labels)
    return label_arrays

def load_independent_as_full_data(data_config, class_counts):
    if data_config.get('label_file') and os.path.exists(data_config['label_file']):
        label_arrays = load_test_labels(data_config['label_file'], class_counts)
    else:
        coi_emb = np.load(data_config['coi_emb'])
        n = coi_emb.shape[0]
        label_arrays = [np.full(n, -1) for _ in range(6)]

    coi_emb = np.load(data_config['coi_emb'])
    coi_MAE_emb = np.load(data_config['coi_MAE_emb'])
    n_samples = coi_emb.shape[0]

    full_data = {
        'coi': torch.FloatTensor(coi_emb),
        'coi_MAE': torch.FloatTensor(coi_MAE_emb),
        'rn16s': torch.zeros((n_samples, 12, 768)),
        'h3': torch.zeros((n_samples, 12, 768)),
        'rn18s': torch.zeros((n_samples, 12, 768)),
        'its1': torch.zeros((n_samples, 12, 768)),
        'its2': torch.zeros((n_samples, 12, 768)),
        'labels': [torch.LongTensor(arr) for arr in label_arrays]
    }
    return full_data

class TaxonomicAssigner:
    def __init__(self, model, reference_db, device='cuda:0'):
        self.model = model
        self.reference_db = reference_db
        self.device = device
        self.model.eval()

        self.modal_shapes = {
            'coi': (12, 768), 'coi_MAE': (768,),
            'rn16s': (12, 768), 'h3': (12, 768), 'rn18s': (12, 768),
            'its1': (12, 768), 'its2': (12, 768)
        }

        self.levels = ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
        self.train_features = {}
        self.train_labels = {}
        self.knn_models = {}
        for level in self.levels:
            if level not in reference_db['training_features']:
                continue
            self.train_features[level] = reference_db['training_features'][level]['features']
            self.train_labels[level] = reference_db['training_features'][level]['labels']
            self.knn_models[level] = NearestNeighbors(n_neighbors=20, metric='cosine', n_jobs=-1)
            self.knn_models[level].fit(self.train_features[level])

        self._child_to_parent = {}
        child_parent_pairs = [
            ('species', 'genus'), ('genus', 'family'), ('family', 'superfamily'),
            ('superfamily', 'order'), ('order', 'subclass')
        ]
        for child, parent in child_parent_pairs:
            if child not in self.train_labels or parent not in self.train_labels:
                continue
            child_labels = self.train_labels[child]
            parent_labels = self.train_labels[parent]
            pairs = defaultdict(list)
            for c, p in zip(child_labels, parent_labels):
                if c != -1 and p != -1:
                    pairs[c].append(p)
            mapping = {}
            for c, plist in pairs.items():
                counter = Counter(plist)
                mapping[c] = counter.most_common(1)[0][0]
            self._child_to_parent[child] = mapping

    def _complete_modalities(self, inputs_embeds):
        batch_size = next(iter(inputs_embeds.values())).size(0)
        completed = {}
        for modal, shape in self.modal_shapes.items():
            if modal in inputs_embeds:
                tensor = inputs_embeds[modal].to(self.device)
                if tensor.dim() == len(shape):
                    if tensor.size(0) != batch_size:
                        tensor = tensor.unsqueeze(0).expand(batch_size, *shape)
                elif tensor.dim() == len(shape) + 1 and tensor.size(0) == batch_size:
                    pass
                else:
                    tensor = tensor.view(batch_size, *shape)
                completed[modal] = tensor
            else:
                completed[modal] = torch.zeros(batch_size, *shape, device=self.device)
        return completed

    def _extract_features(self, inputs_embeds):
        completed = self._complete_modalities(inputs_embeds)
        model_input = {'embeds': completed}
        with torch.no_grad():
            _, level_features = self.model(model_input, return_features=True)
        features = {}
        for level in self.levels:
            if level in level_features:
                feat = level_features[level].cpu().numpy()
                norm = np.linalg.norm(feat, axis=1, keepdims=True)
                norm[norm == 0] = 1e-12
                features[level] = feat / norm
        return features

    def _predict_level(self, level, test_feats, k=10):
        knn = self.knn_models[level]
        distances, indices = knn.kneighbors(test_feats, n_neighbors=k)
        centroids_dict = self.reference_db['centroids'][level]
        class_ids = sorted(centroids_dict.keys())
        centroids = np.array([centroids_dict[c] for c in class_ids])
        norm_c = np.linalg.norm(centroids, axis=1, keepdims=True)
        norm_c[norm_c == 0] = 1e-12
        centroids_norm = centroids / norm_c
        centroid_dists = 1 - np.dot(test_feats, centroids_norm.T)

        preds = []
        topk_info = []
        conf_details = []
        for i, idx_list in enumerate(indices):
            neighbor_labels = self.train_labels[level][idx_list]
            unique, counts = np.unique(neighbor_labels, return_counts=True)
            pred = unique[np.argmax(counts)]
            preds.append(pred)
            sorted_idx = np.argsort(counts)[::-1]
            topk = [(unique[idx], counts[idx] / k) for idx in sorted_idx[:min(3, len(unique))]]
            topk_info.append(topk)

            dist_nearest = distances[i][0]
            class_idx = class_ids.index(pred)
            dist_centroid = centroid_dists[i, class_idx]
            class_stats = self.reference_db['within_distances'][level].get(pred, {})
            mean = class_stats.get('mean', 1.0)
            p50 = class_stats.get('percentiles', {}).get(50, 1.0)
            p75 = class_stats.get('percentiles', {}).get(75, 1.0)
            p90 = class_stats.get('percentiles', {}).get(90, 1.0)
            p95 = class_stats.get('percentiles', {}).get(95, 1.0)
            p95_ratio = dist_nearest / p95 if p95 > 0 else np.inf

            if p95_ratio <= 0.6:
                conf_level = "Highly-Reliable"
            elif p95_ratio <= 0.8:
                conf_level = "Reliable"
            elif p95_ratio <= 1.0:
                conf_level = "Potentially-Reliable"
            else:
                conf_level = "Uncertain"

            centroid_vec = self.reference_db['centroids'][level].get(pred, None)
            conf_details.append({
                'dist_to_nearest': dist_nearest,
                'dist_to_centroid': dist_centroid,
                'mean_ratio': dist_nearest / mean if mean > 0 else np.inf,
                'p50_ratio': dist_nearest / p50 if p50 > 0 else np.inf,
                'p75_ratio': dist_nearest / p75 if p75 > 0 else np.inf,
                'p90_ratio': dist_nearest / p90 if p90 > 0 else np.inf,
                'p95_ratio': p95_ratio,
                'confidence_level': conf_level,
                'predicted_class_stats': {
                    'n_samples': class_stats.get('n_samples'),
                    'mean': mean,
                    'std': class_stats.get('std'),
                    'percentiles': {50: p50, 75: p75, 90: p90, 95: p95, 99: class_stats.get('percentiles', {}).get(99, np.nan)},
                    'centroid': centroid_vec
                }
            })
        return np.array(preds), distances, topk_info, conf_details

    def predict(self, inputs_embeds, k=10, confidence_thresh=None, enforce_consistency=True):
        if isinstance(inputs_embeds, dict) and 'embeds' in inputs_embeds:
            inputs_embeds = inputs_embeds['embeds']
        features = self._extract_features(inputs_embeds)
        raw = {}
        for level in self.levels:
            if level not in features:
                continue
            preds, dists, topk, conf = self._predict_level(level, features[level], k=k)
            raw[level] = (preds, dists, topk, conf)

        if enforce_consistency:
            ordered = ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
            prev_preds = None
            for i, level in enumerate(ordered):
                if level not in raw:
                    continue
                preds = raw[level][0]
                if prev_preds is not None and level in self._child_to_parent:
                    parent_map = self._child_to_parent[level]
                    for idx in range(len(preds)):
                        child = preds[idx]
                        parent = prev_preds[idx]
                        if child != -1 and parent != -1 and (child not in parent_map or parent_map[child] != parent):
                            preds[idx] = -1
                            raw[level][3][idx]['confidence_level'] = f"Inconsistent with {ordered[i-1]}"
                            raw[level][3][idx]['predicted_class_stats']['n_samples'] = None
                    raw[level] = (preds, raw[level][1], raw[level][2], raw[level][3])
                prev_preds = preds

        final = {}
        for level, (preds, dists, topk, conf) in raw.items():
            if confidence_thresh is not None:
                unreliable = [d['p95_ratio'] > confidence_thresh for d in conf]
                preds[unreliable] = -1
            name_map = self.reference_db.get('class_names', {}).get(level, {})
            pred_names = [name_map.get(p, f"Unknown_{p}") for p in preds]
            topk_names = []
            for sample_topk in topk:
                sample_names = [(name_map.get(c, f"Unknown_{c}"), v) for c, v in sample_topk]
                topk_names.append(sample_names)
            final[level] = {
                'predictions': preds,
                'names': np.array(pred_names),
                'distances': dists,
                'top_k': topk_names,
                'confidence': conf
            }
        return final

def main():
    parser = argparse.ArgumentParser(description="Taxonomic assignment using COI + COI_MAE only.")
    parser.add_argument("--coi_emb", required=True)
    parser.add_argument("--coi_mae_emb", required=True)
    # 其他模态参数保留但不使用
    parser.add_argument("--rn16s_emb", help="(Ignored)")
    parser.add_argument("--rn16s_index", help="(Ignored)")
    parser.add_argument("--h3_emb", help="(Ignored)")
    parser.add_argument("--h3_index", help="(Ignored)")
    parser.add_argument("--rn18s_emb", help="(Ignored)")
    parser.add_argument("--rn18s_index", help="(Ignored)")
    parser.add_argument("--its1_emb", help="(Ignored)")
    parser.add_argument("--its1_index", help="(Ignored)")
    parser.add_argument("--its2_emb", help="(Ignored)")
    parser.add_argument("--its2_index", help="(Ignored)")

    parser.add_argument("--label_file", help="Optional label file for accuracy")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--confidence_thresh", type=float, default=None)
    parser.add_argument("--enforce_consistency", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"Using device: {device}")

    print("Loading model and reference database...")
    from model import CurriculumDMGHANmae
    model = CurriculumDMGHANmae(BASE_CONFIG, curriculum_stage=2).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    with open(REF_DB_PATH, 'rb') as f:
        reference_db = pickle.load(f)
    assigner = TaxonomicAssigner(model, reference_db, device=device)

    data_config = {
        'label_file': args.label_file if args.label_file else None,
        'coi_emb': args.coi_emb,
        'coi_MAE_emb': args.coi_mae_emb,
    }
    full_data = load_independent_as_full_data(data_config, BASE_CONFIG['n_classes'])
    input_embeds = {modal: full_data[modal].to(device) for modal in ['coi', 'coi_MAE'] if modal in full_data}

    print("Performing taxonomic assignment...")
    result = assigner.predict(input_embeds, k=args.k, confidence_thresh=args.confidence_thresh, enforce_consistency=args.enforce_consistency)

    n_samples = len(full_data['coi'])
    rows = []
    for i in range(n_samples):
        row = {}
        for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']:
            if level not in result:
                continue
            pred_name = result[level]['names'][i]
            conf = result[level]['confidence'][i]
            stats = conf['predicted_class_stats']
            row[f'{level}_predicted'] = pred_name
            row[f'{level}_p95_ratio'] = conf['p95_ratio']
            row[f'{level}_confidence_level'] = conf['confidence_level']
            row[f'{level}_dist_nearest'] = conf['dist_to_nearest']
            row[f'{level}_dist_centroid'] = conf['dist_to_centroid']
            row[f'{level}_within_n'] = stats['n_samples']
            row[f'{level}_within_mean'] = stats['mean']
            row[f'{level}_within_std'] = stats['std']
            row[f'{level}_within_median'] = stats['percentiles'][50]
            row[f'{level}_within_p75'] = stats['percentiles'][75]
            row[f'{level}_within_p95'] = stats['percentiles'][95]
            topk_str = "; ".join([f"{name}:{prop:.2f}" for name, prop in result[level]['top_k'][i]])
            row[f'{level}_top3'] = topk_str
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to {args.output_csv}")

    if args.label_file and os.path.exists(args.label_file):
        print("\nComputing classification accuracy...")
        true_labels = {level: full_data['labels'][i].numpy() for i, level in enumerate(['subclass','order','superfamily','family','genus','species'])}
        pred_labels = {level: result[level]['predictions'] for level in result if level in true_labels}
        accuracy = {}
        for level in true_labels:
            if level not in pred_labels:
                continue
            y_true = true_labels[level]
            y_pred = pred_labels[level]
            valid = y_true != -1
            if np.any(valid):
                correct = (y_true[valid] == y_pred[valid]).sum()
                total = valid.sum()
                acc = correct / total
                accuracy[level] = {'correct': correct, 'total': total, 'accuracy': acc}
            else:
                accuracy[level] = {'correct': 0, 'total': 0, 'accuracy': np.nan}
        print("\n=== Classification Accuracy ===")
        for level in accuracy:
            stats = accuracy[level]
            print(f"{level.capitalize():12} : {stats['correct']:6d} / {stats['total']:6d} = {stats['accuracy']:.4f}")
        acc_csv = args.output_csv.replace('.csv', '_accuracy.csv')
        acc_df = pd.DataFrame.from_dict(accuracy, orient='index')
        acc_df.to_csv(acc_csv)
        print(f"Accuracy saved to {acc_csv}")

if __name__ == "__main__":
    main()

