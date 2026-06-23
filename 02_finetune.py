
import numpy as np
import torch
import os
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split, KFold

# 导入你的模型和训练函数（根据实际路径调整）
from model import CurriculumDMGHANmae
from addMAEtrain import *
from addMAEtest import load_test_labels, FixedMultiModalTesterMAE
from dataset import MultiModalCOIDataset
from train import HierarchicalLoss   # 或直接从 model 导入

DEVICE = torch.device("cuda:0")




# ==================== 配置 ====================
PRETRAINED_MODEL = "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/pretrained_models/addMAE_stage2_multimodal_fulltuning_BestMeanAcc.pt"
FINAL_MODEL_SAVE_PATH = "/data1/yebin/SnailDist/saved_models/contrastive_model_Indp.pt"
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

# ==================== 1. 加载合并后的训练集 ====================
print("Loading merged training data...")
merged_data = torch.load(MERGED_DATA_TRAIN)
print(f"merged training samples: {len(merged_data['coi'])}")


# ==================== 2. 创建完整数据集对象 ====================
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


# ==================== 3. 修改训练函数以接受外部划分 ====================
def train_model_fold(train_dataset, val_dataset, config, save_path):
    """
    使用给定的训练和验证数据集训练模型（不进行内部随机拆分）。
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
                              collate_fn=collate_fn, pin_memory=True, drop_last=True)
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

    best_val_acc = 0.0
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

        # 验证
        val_metrics = evaluate_model(model, val_loader, DEVICE)  # 返回每个层级的 acc 和 f1
        # 计算平均准确率（所有层级平均，或只关注特定层级，这里用全部）
        current_acc = np.mean([val_metrics[level]['accuracy'] for level in val_metrics])
        print(f"Epoch {epoch+1} | Val Acc (mean all levels): {current_acc:.4f}")
        print("Validation per-level accuracy:")
        for level in ['subclass','order','superfamily','family','genus','species']:
            print(f"  {level}: {val_metrics[level]['accuracy']:.4f}")

        if current_acc > best_val_acc:
            best_val_acc = current_acc
            best_val_metrics = {level: val_metrics[level]['accuracy'] for level in val_metrics}
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(save_path))
    return model, best_val_acc, best_val_metrics



#Level subclass: 2 classes with >= 10 samples
#Level order: 23 classes with >= 10 samples
#Level superfamily: 97 classes with >= 10 samples
#Level family: 322 classes with >= 10 samples
#Level genus: 2063 classes with >= 10 samples
#Level species: 2212 classes with >= 10 samples

# ==================== 4. 交叉验证 ====================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
fold_results = []   # 存储每折的平均准确率
fold_level_metrics = []  # 存储每折的各层级准确率

for fold, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
    print(f"\n========== Fold {fold+1} ==========")
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)

    model = CurriculumDMGHANmae(base_config, curriculum_stage=2).to(DEVICE)
    model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=DEVICE), strict=True)
    model.train()

    fold_save_path = f"/data1/yebin/SnailDist/saved_models/fold_{fold+1}_model.pt"
    _, val_acc, level_metrics = train_model_fold(train_subset, val_subset, base_config, fold_save_path)
    fold_results.append(val_acc)
    fold_level_metrics.append(level_metrics)
    print(f"Fold {fold+1} validation accuracy (mean): {val_acc:.4f}")

print("\n========== Cross-Validation Results ==========")
print(f"Mean accuracy (all levels): {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
# 计算各层级的平均准确率
levels = ['subclass','order','superfamily','family','genus','species']
for level in levels:
    level_accs = [metrics[level] for metrics in fold_level_metrics if level in metrics]
    if level_accs:
        print(f"{level}: {np.mean(level_accs):.4f} ± {np.std(level_accs):.4f}")





# ==================== 5. 用全部数据训练最终模型 ====================
print("\n========== Training final model on full dataset ==========")
# 这里使用原始的训练函数（内部会再做 90/10 划分）或直接使用 train_model_fold 但将整个数据集作为训练集（无验证）
# 我们选择使用全部数据训练，不划分验证（或者可以保留一部分用于早停，但最终模型应尽可能利用所有数据）
# 为了早停，我们可以仍做 90/10 划分，但最终保存的模型是验证集最好的那一版。
final_model = CurriculumDMGHANmae(base_config, curriculum_stage=2).to(DEVICE)
final_model.load_state_dict(torch.load(PRETRAINED_MODEL, map_location=DEVICE), strict=True)
final_model.train()

# 使用全部数据作为训练，但留出一小部分用于早停（例如 5%）
train_size = int(0.95 * len(full_dataset))
val_size = len(full_dataset) - train_size
final_train, final_val = torch.utils.data.random_split(full_dataset, [train_size, val_size],
                                                       generator=torch.Generator().manual_seed(42))

final_model, best_acc, best_metrics = train_model_fold(final_train, final_val, base_config, FINAL_MODEL_SAVE_PATH)
print(f"Final model validation accuracy (mean): {best_acc:.4f}")

