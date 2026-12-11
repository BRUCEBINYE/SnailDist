import numpy as np
import torch
import os
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split, KFold

# Import your model and training functions (adjust according to actual paths)
from model import CurriculumDMGHANmae
from addMAEtrain import *
from addMAEtest import load_test_labels, FixedMultiModalTesterMAE
from dataset import MultiModalCOIDataset
from train import HierarchicalLoss   # Or import directly from model

DEVICE = torch.device("cuda:0")




# ==================== Configuration ====================
PRETRAINED_MODEL = "/data1/yebin/SnailBaLLsp-v1.0/pretrained_models/addMAE_stage2_multimodal_fulltuning_BestMeanAcc.pt"
FINAL_MODEL_SAVE_PATH = "/data1/yebin/SnailDist_v1/saved_models/contrastive_model_Indp.pt"
MERGED_DATA_TRAIN = "/data1/yebin/SnailDist/data/TrainValTestIndptest_data_SnailBaLLsp.pt"


base_config = {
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


#MIN_SAMPLES = 10
TEMPERATURE = 2.0
EPOCHS = 50

# ==================== 1. Load merged training set ====================
print("Loading merged training data...")
merged_data = torch.load(MERGED_DATA_TRAIN)
print(f"merged training samples: {len(merged_data['coi'])}")


# ==================== 2. Create full dataset object ====================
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


# ==================== 3. Modify training function to accept external splits ====================
def train_model_fold(model, train_dataset, val_dataset, config, save_path):
    """
    Train the model using the given training and validation datasets (without internal random splitting).
    """
    def collate_fn(batch):
        collated = {
            'embeds': {
                'coi': torch.stack([item['embeds']['coi'] for item in batch]),
                'coi_MAE': torch.stack([item['embeds']['coi_MAE'] for item in batch]),
                'rn16s': torch.stack([item['embeds']['rn16s'] for item in batch]),
                'h3': torch.stack([item['embeds']['h3'] for item in batch]),
                'rn18s': torch.stack([item['embeds']['rn18s'] for item in batch]),
                'its1': torch.stack([item['embeds']['its1'] for item in batch]),
                'its2': torch.stack([item['embeds']['its2'] for item in batch]),
            },
            'labels': {
                level: torch.stack([item['labels'][level] for item in batch])
                for level in ['subclass','order','superfamily','family','genus','species']
            }
        }
        return collated

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True,
                              collate_fn=collate_fn, pin_memory=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False,
                            collate_fn=collate_fn, pin_memory=True)

    #valid_classes = get_valid_classes(train_dataset, levels=['subclass','order','superfamily','family','genus','species'], min_samples=MIN_SAMPLES)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['learning_rate'],
        weight_decay=0.01
    )
    cls_criterion = HierarchicalLoss(weights=config['loss_weights'])
    #cont_criterion = HierarchicalContrastiveLoss(temperature=TEMPERATURE, min_samples_per_class=MIN_SAMPLES)

    best_val_acc = float('-inf')
    best_val_metrics = None
    patience_counter = 0
    patience = 10

    for epoch in range(config['epochs']):
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            inputs = {'embeds': {k: v.to(DEVICE) for k, v in batch['embeds'].items()}}
            targets = {level: batch['labels'][level].to(DEVICE) for level in batch['labels']}
            optimizer.zero_grad()
            outputs, features = model(inputs, return_features=True)
            cls_loss = cls_criterion(outputs, targets)

            

            total_loss = cls_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()

            if (batch_idx+1) % max(1, len(train_loader)//10) == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | "
                      f"Loss: {running_loss/(batch_idx+1):.4f} | Cls: {running_cls_loss/(batch_idx+1):.4f}")

        # Validation
        val_metrics = evaluate_model(model, val_loader, DEVICE)  # Return acc and f1 for each level
        # Compute average accuracy (average over all levels, or focus on specific levels; here we use all)
        current_acc = np.mean([val_metrics[level]['accuracy'] for level in val_metrics])
        print(f"Epoch {epoch+1} | Val Acc (mean all levels): {current_acc:.4f}")
        print("Validation per-level accuracy:")
        for level in ['subclass','order','superfamily','family','genus','species']:
            print(f"  {level}: {val_metrics[level]['accuracy']:.4f}")

        if current_acc > best_val_acc:
            best_val_acc = current_acc
            best_val_metrics = {level: val_metrics[level]['accuracy'] for level in val_metrics}
            patience_counter = 0
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if not os.path.exists(save_path):
        raise RuntimeError(f'No best-model checkpoint was saved: {save_path}')
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    return model, best_val_acc, best_val_metrics



#Level subclass: 2 classes with >= 10 samples
#Level order: 23 classes with >= 10 samples
#Level superfamily: 97 classes with >= 10 samples
#Level family: 322 classes with >= 10 samples
#Level genus: 2063 classes with >= 10 samples
#Level species: 2212 classes with >= 10 samples

# ==================== 4. Cross-validation ====================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_results = []   # Store the mean accuracy of each fold
fold_level_metrics = []  # Store the per-level accuracy of each fold

for fold, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
    print(f"\n========== Fold {fold+1} ==========")
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)

    model = CurriculumDMGHANmae(base_config, curriculum_stage=2).to(DEVICE)
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=DEVICE), strict=True)
    model.train()

    fold_save_path = f"/data1/yebin/SnailDist/saved_models/fold_{fold+1}_model.pt"
    model, val_acc, level_metrics = train_model_fold(
        model, train_subset, val_subset, base_config, fold_save_path
    )
    fold_results.append(val_acc)
    fold_level_metrics.append(level_metrics)
    print(f"Fold {fold+1} validation accuracy (mean): {val_acc:.4f}")

print("\n========== Cross-Validation Results ==========")
print(f"Mean accuracy (all levels): {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
# Compute the average accuracy per level
levels = ['subclass','order','superfamily','family','genus','species']
for level in levels:
    level_accs = [metrics[level] for metrics in fold_level_metrics if level in metrics]
    if level_accs:
        print(f"{level}: {np.mean(level_accs):.4f} ± {np.std(level_accs):.4f}")


#Mean accuracy (all levels): 0.9873 ± 0.0030
#subclass: 0.9993 ± 0.0003
#order: 0.9960 ± 0.0010
#superfamily: 0.9943 ± 0.0017
#family: 0.9901 ± 0.0022
#genus: 0.9870 ± 0.0038
#species: 0.9569 ± 0.0097




# ==================== 5. Train the final model on the full training data ====================
print("\\n========== Training final model on full dataset ==========")

# The final model must be re-initialized from the original pretrained weights and cannot reuse the model trained in any cross-validation fold.
final_model = CurriculumDMGHANmae(base_config, curriculum_stage=2).to(DEVICE)
final_model.load_state_dict(
    torch.load(PRETRAINED_MODEL, map_location=DEVICE),
    strict=True
)

# Fixed random split: 95% for gradient training, 5% for early stopping and model selection.
# Note: this 5% is not an independent test set, and its accuracy cannot be used as the final independent generalization performance.
train_size = int(0.95 * len(full_dataset))
val_size = len(full_dataset) - train_size
if train_size == 0 or val_size == 0:
    raise ValueError(
        f"Dataset too small for a 95/5 split: n={len(full_dataset)}, "
        f"train={train_size}, val={val_size}"
    )

final_train, final_val = torch.utils.data.random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# Save the split indices to ensure the final training/early-stopping split is reproducible and auditable.
split_dir = os.path.dirname(os.path.abspath(FINAL_MODEL_SAVE_PATH))
os.makedirs(split_dir, exist_ok=True)
final_split_path = os.path.join(split_dir, "final_95_5_split_indices.pt")
torch.save(
    {
        "train_indices": final_train.indices,
        "validation_indices": final_val.indices,
        "random_seed": 42,
        "train_fraction": 0.95,
        "validation_fraction": 0.05,
        "n_total": len(full_dataset),
    },
    final_split_path
)
print(f"Final training samples: {len(final_train)}")
print(f"Final early-stopping samples: {len(final_val)}")
print(f"Saved final split indices: {final_split_path}")

# Explicitly pass in final_model to ensure the optimizer, training, validation, and best-weight restoration all apply to this model.
final_model, best_acc, best_metrics = train_model_fold(
    final_model,
    final_train,
    final_val,
    base_config,
    FINAL_MODEL_SAVE_PATH
)
print(f"Final model early-stopping validation accuracy (mean): {best_acc:.4f}")
print("Final model best validation per-level accuracy:")
for level, acc in best_metrics.items():
    print(f"  {level}: {acc:.4f}")
print(f"Final model checkpoint saved to: {FINAL_MODEL_SAVE_PATH}")

# Final model early-stopping validation accuracy (mean): 0.9877
# subclass: 0.9994
#  order: 0.9966
#  superfamily: 0.9939
#  family: 0.9910
#  genus: 0.9901
#  species: 0.9549
