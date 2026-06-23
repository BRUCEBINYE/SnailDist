

import numpy as np
import pandas as pd

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
#from mamba_ssm import Mamba
from sklearn.metrics import accuracy_score, f1_score

from model import *
from dataset import *

DEVICE = torch.device("cuda:0")




# Evaluate
def evaluate_model(model, dataloader, device):
    model.eval()
    metrics = {level: {'true': [], 'pred': []} for level in model.classifiers.keys()}
    
    with torch.no_grad():
        for batch in dataloader:
            # Correctly pass the input of dictionary structure
            inputs = {
                'embeds': {
                    k: v.to(device, non_blocking=True)
                    for k, v in batch['embeds'].items()
                }
            }
            outputs = model(inputs)
            
            for level in metrics.keys():
                preds = torch.argmax(outputs[level], dim=1).cpu().numpy()
                trues = batch['labels'][level].numpy()
                metrics[level]['true'].extend(trues)
                metrics[level]['pred'].extend(preds)
    
    # Calculate metrics
    results = {}
    for level in metrics.keys():
        y_true = np.array(metrics[level]['true'])
        y_pred = np.array(metrics[level]['pred'])
        
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted')  # Weighted F1
        results[level] = {'accuracy': acc, 'f1': f1}
    
    return results

# Verify loss calculation
def evaluate_loss(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            # Correctly pass the input of dictionary structure
            inputs = {
                'embeds': {
                    k: v.to(device, non_blocking=True)
                    for k, v in batch['embeds'].items()
                }
            }
            targets = {
                level: batch['labels'][level].to(device)
                for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
            }
            outputs = model(inputs)
            total_loss += criterion(outputs, targets).item()
    return total_loss / len(dataloader)




def train_coi_only(model, full_data, config, best_model_path):
    # Create a dataset containing only COI
    coi_dataset = MultiModalCOIDataset(
        embeddings_dict = {
            'coi': full_data['coi'],
            'coi_MAE': full_data['coi_MAE']
        }, 
        labels = full_data['labels']
    )
    
    # Divide the training set and validation set
    train_size = int(0.9 * len(coi_dataset))  # train:val=9:1
    val_size = len(coi_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        coi_dataset, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["batch_size"],
        shuffle=True,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["batch_size"],
        pin_memory=True
    )
    
    # Initialize optimizer and loss function
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=config["learning_rate"]
    )
    criterion = HierarchicalLoss(weights=[1.2, 1.0, 0.8, 0.6, 0.4, 0.2])
    
    # Early stop parameters
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    patience = 30
    #best_model_path = f"./saved_models_run7_MultiBarcodes/coi_stage0_best_{hash(str(config))}.pt"
    
    # Training epoch
    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0
        
        # Training
        for batch in train_loader:
            # Data preparing
            inputs = {
                'embeds': {
                    'coi': batch['embeds']['coi'].to(DEVICE),
                    'coi_MAE': batch['embeds']['coi_MAE'].to(DEVICE)
                }
            }
            
            targets = {
                level: batch['labels'][level].to(DEVICE)
                for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
            }

            #print(f"Input device: {inputs['embeds']['coi'].device}")

            # Verify device consistency
            assert inputs['embeds']['coi'].device == DEVICE, "The input data is not on GPU"
            for level in targets:
                assert targets[level].device == DEVICE, f"The label {level} is not on GPU"
            
            # Forward propagation
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            # Back Propagation
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            running_loss += loss.item()
        
        # Validation
        val_loss = evaluate_loss(model, val_loader, criterion, DEVICE)
        val_metrics = evaluate_model(model, val_loader, DEVICE)
        current_acc = np.mean([val_metrics[level]['accuracy'] for level in ['family', 'genus', 'species']])
        
        # Print log
        train_loss = running_loss / len(train_loader)
        print(f"[Stage 0] Epoch {epoch+1}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print("Validation Metrics:")
        for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']:
            print(f"- {level.capitalize()}: "
                  f"Acc={val_metrics[level]['accuracy']:.4f} | "
                  f"F1={val_metrics[level]['f1']:.4f}")
        print("--------------------------")
        
        # The early stop is based on verifying MEAN accuracy of 'family', 'genus', 'species'
        if current_acc > best_val_acc:
            best_val_acc = current_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
    
    # Load the best model
    model.load_state_dict(torch.load(best_model_path))
    print(f"\n# COI Only Training Completed #"
          f"Best Val Loss: {best_val_loss:.4f}")
    print("\n")
    return model




def train_multimodal(model, full_data, config, best_model_path):
    # Create the complete multi-modal data (including coi_MAE)
    multimodal_dataset = MultiModalCOIDataset(
        embeddings_dict={
            'coi': full_data['coi'],
            'coi_MAE': full_data.get('coi_MAE', torch.zeros_like(full_data['coi'][:, 0, :])),
            'rn16s': full_data['rn16s'],
            'h3': full_data['h3'],
            'rn18s': full_data['rn18s'],
            'its1': full_data['its1'],
            'its2': full_data['its2'],
        },
        labels=full_data['labels']
    )
    
    # Training and validating set (9:1)
    train_size = int(0.9 * len(multimodal_dataset))
    val_size = len(multimodal_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        multimodal_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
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
                for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
            }
        }
        return collated
    
    # Create data loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Initialization of optimizer and loss function
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["learning_rate"],
        weight_decay=0.01
    )
    criterion = HierarchicalLoss(weights=[1.2, 1.0, 0.8, 0.6, 0.4, 0.2])
    
    # Parameters
    best_val_acc = 0.0
    patience_counter = 0
    patience = 30
    
    # Training epoch
    for epoch in range(config["epochs"]):
        model.train()
        running_loss = 0.0
        total_batches = len(train_loader)
        
        for batch_idx, batch in enumerate(train_loader):
            # Prepare the input data (including coi_MAE)
            inputs = {
                'embeds': {
                    'coi': batch['embeds']['coi'].to(DEVICE, non_blocking=True),
                    'coi_MAE': batch['embeds']['coi_MAE'].to(DEVICE, non_blocking=True),
                    'rn16s': batch['embeds']['rn16s'].to(DEVICE, non_blocking=True),
                    'h3': batch['embeds']['h3'].to(DEVICE, non_blocking=True),
                    'rn18s': batch['embeds']['rn18s'].to(DEVICE, non_blocking=True),
                    'its1': batch['embeds']['its1'].to(DEVICE, non_blocking=True),
                    'its2': batch['embeds']['its2'].to(DEVICE, non_blocking=True)
                }
            }
            
            # Prepare the target label
            targets = {
                level: batch['labels'][level].to(DEVICE, non_blocking=True)
                for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
            }
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, norm_type=2)
            optimizer.step()
            
            # Loss
            running_loss += loss.item()
            
            # Print the epoch
            if (batch_idx + 1) % max(1, int(0.1 * total_batches)) == 0:
                current_loss = running_loss / (batch_idx + 1)
                print(f"Epoch {epoch+1} | Batch {batch_idx+1}/{total_batches} | Loss: {current_loss:.4f}")
        
        # Validation
        val_loss = evaluate_loss(model, val_loader, criterion, DEVICE)
        val_metrics = evaluate_model(model, val_loader, DEVICE)
        current_acc = np.mean([val_metrics[level]['accuracy'] for level in ['family', 'genus', 'species']])
        
        # Early stop and save the results
        if current_acc > best_val_acc:
            best_val_acc = current_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        # Print log
        avg_train_loss = running_loss / len(train_loader)
        print(f"\n[Stage {model.curriculum_stage}] Epoch {epoch+1}/{config['epochs']} | "
              f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print("Validation Metrics:")
        for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']:
            print(f"- {level.capitalize()}: "
                  f"Acc={val_metrics[level]['accuracy']:.4f} | "
                  f"F1={val_metrics[level]['f1']:.4f}")
        print("--------------------------")
    
    # Load the best model
    model.load_state_dict(torch.load(best_model_path))
    print(f"\n=== Multimodal Training (Stage {model.curriculum_stage}) Completed ==="
          f"Best Val Loss: {best_val_acc:.4f}")
    return model





def test_model(model, test_loader, device):
    model.eval()
    metrics = {level: {'true': [], 'pred': []} for level in model.classifiers.keys()}
    
    with torch.no_grad():
        for batch in test_loader:
            inputs = {
                'embeds': {
                    k: v.to(device, non_blocking=True)
                    for k, v in batch['embeds'].items()
                }
            }
            outputs = model(inputs)
            
            for level in metrics.keys():
                preds = torch.argmax(outputs[level], dim=1).cpu().numpy()
                trues = batch['labels'][level].numpy()
                metrics[level]['true'].extend(trues)
                metrics[level]['pred'].extend(preds)
    
    # Calculate metrics
    results = {}
    for level in metrics.keys():
        y_true = np.array(metrics[level]['true'])
        y_pred = np.array(metrics[level]['pred'])
        
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted')  # weighted F1
        results[level] = {'accuracy': acc, 'f1': f1}
    
    return results







def test_model_ValidSample(model, test_loader, config):
    """Evaluate on labeled data in the target domain and return accuracy and F1 score"""
    model.eval()

    metrics = {
        level: {
            'true': [],
            'pred': [],
            'accuracy': 0.0,
            'f1': 0.0,
            'count': 0
        } for level in model.classifiers
    }
    
    with torch.no_grad():
        for batch in test_loader:
            #-------- Only process full-labeled samples --------#
            valid_indices = [i for i, label in enumerate(batch['labels']['species']) 
                            if label != -1]  # Assuming -1 is an invalid label
            
            if not valid_indices:
                continue
                
            # Extract effective samples
            valid_embeds = {
                k: v[valid_indices].to(DEVICE) for k, v in batch['embeds'].items()
            }
            valid_labels = {
                level: batch['labels'][level][valid_indices].to(DEVICE) 
                for level in batch['labels']
            }
            
            # Prediction based solely on valid samples (full-labeled samples)
            outputs = model({'embeds': valid_embeds})
            
            # Print results
            for level in metrics:
                preds = torch.argmax(outputs[level], dim=1).cpu().numpy()
                trues = valid_labels[level].cpu().numpy()
                metrics[level]['true'].extend(trues)
                metrics[level]['pred'].extend(preds)
                metrics[level]['count'] += len(trues)
    
    # Calculate accuracy and F1 score
    results = {}
    for level in metrics:
        if metrics[level]['count'] > 0:
            trues = metrics[level]['true']
            preds = metrics[level]['pred']
            
            # Calculate accuracy based on valid samples
            acc = accuracy_score(trues, preds)
            
            if len(set(trues)) > 2:
                f1 = f1_score(trues, preds, average='weighted')
            else:
                f1 = f1_score(trues, preds, average='binary')
            
            metrics[level]['accuracy_valid'] = acc
            metrics[level]['f1_valid'] = f1

            results[level] = {
                'count_valid': metrics[level]['count'],
                'accuracy_valid': acc,
                'f1_valid': f1,
            }
        else:
            results[level] = {
                'count_valid': 0,
                'accuracy_valid': 0.0,
                'f1_valid': 0.0,
            }
    
    return results









def get_valid_classes(dataset, levels=['subclass','order','superfamily','family','genus','species'], min_samples=10):
    """
    统计训练集中每个层级各个类别的样本数，返回有效类别集合。
    dataset: 是 MultiModalCOIDataset 实例或 Subset，需要能访问标签。
    """
    from collections import Counter
    valid_classes = {}
    for level in levels:
        # 收集所有标签
        all_labels = []
        for i in range(len(dataset)):
            # 根据 dataset 的结构获取标签（可能为 Subset）
            sample = dataset[i]
            if isinstance(sample, dict):
                label = sample['labels'][level].item()
            else:
                # 若 dataset 是 Subset，则 sample 是原数据集的 item
                label = sample['labels'][level].item()
            all_labels.append(label)
        counter = Counter(all_labels)
        valid = {cls for cls, cnt in counter.items() if cnt >= min_samples}
        print(f"Level {level}: {len(valid)} classes with >= {min_samples} samples")
        valid_classes[level] = valid
    return valid_classes

def train_multimodal_contrastive(model, full_data, config, best_model_path, 
                                 min_samples=10, contrast_weight=0.5, temperature=0.07):
    """
    训练多模态模型，同时使用分类损失和对比损失。
    full_data: 字典，包含所有模态的嵌入和标签（train+val 子集）
    config: 训练配置
    best_model_path: 保存最佳模型的路径
    min_samples: 对比损失考虑的最小样本数
    contrast_weight: 对比损失的权重
    temperature: 对比损失温度
    """
    # 创建完整多模态数据集
    multimodal_dataset = MultiModalCOIDataset(
        embeddings_dict={
            'coi': full_data['coi'],
            'coi_MAE': full_data.get('coi_MAE', torch.zeros_like(full_data['coi'][:,0,:])),
            'rn16s': full_data['rn16s'],
            'h3': full_data['h3'],
            'rn18s': full_data['rn18s'],
            'its1': full_data['its1'],
            'its2': full_data['its2'],
        },
        labels=full_data['labels']
    )

    # 划分训练/验证集
    train_size = int(0.9 * len(multimodal_dataset))
    val_size = len(multimodal_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        multimodal_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # 统计训练集中有效的类别（样本数 ≥ min_samples）
    valid_classes = get_valid_classes(train_dataset, levels=['subclass','order','superfamily','family','genus','species'], min_samples=min_samples)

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

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        collate_fn=collate_fn,
        pin_memory=True
    )

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['learning_rate'],
        weight_decay=0.01
    )
    cls_criterion = HierarchicalLoss(weights=[1.2,1.0,0.8,0.6,0.4,0.2])
    cont_criterion = HierarchicalContrastiveLoss(temperature=temperature, min_samples_per_class=min_samples)

    best_val_acc = 0.0
    patience_counter = 0
    patience = 30

    for epoch in range(config['epochs']):
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_cont_loss = 0.0
        total_batches = len(train_loader)

        for batch_idx, batch in enumerate(train_loader):
            # 将数据移至设备
            inputs = {
                'embeds': {
                    k: v.to(DEVICE, non_blocking=True)
                    for k, v in batch['embeds'].items()
                }
            }
            targets = {
                level: batch['labels'][level].to(DEVICE, non_blocking=True)
                for level in ['subclass','order','superfamily','family','genus','species']
            }

            # 前向传播
            optimizer.zero_grad()
            outputs, features = model(inputs, return_features=True)   # 需要修改 model 的 forward 支持返回特征

            for level in outputs:
                logits = outputs[level]
                #print(f"{level} logits: min={logits.min():.2f}, max={logits.max():.2f}, mean={logits.mean():.2f}")

            # 分类损失
            cls_loss = cls_criterion(outputs, targets)

            # 对比损失（仅在需要时计算）
            cont_loss = 0.0
            if contrast_weight > 0:
                # 提取各层级的特征（这些特征应该是 256 维向量）
                level_features = {}
                for level in ['subclass','order','superfamily','family','genus','species']:
                    # 我们需要从模型中获取对应层级的特征。假设 model 的 forward 返回字典 outputs 和 features_dict
                    if level in features:
                        level_features[level] = features[level]   # (batch, dim)
                if level_features:
                    cont_loss = cont_criterion(level_features, targets, valid_classes)

            total_loss = cls_loss + contrast_weight * cont_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, norm_type=2)
            optimizer.step()

            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_cont_loss += cont_loss.item() if isinstance(cont_loss, torch.Tensor) else cont_loss

            if (batch_idx + 1) % max(1, int(0.1 * total_batches)) == 0:
                print(f"Epoch {epoch+1} | Batch {batch_idx+1}/{total_batches} | "
                      f"Loss: {running_loss/(batch_idx+1):.4f} | "
                      f"Cls: {running_cls_loss/(batch_idx+1):.4f} | "
                      f"Cont: {running_cont_loss/(batch_idx+1):.4f}")

        # 验证
        val_metrics = evaluate_model(model, val_loader, DEVICE)
        current_acc = np.mean([val_metrics[level]['accuracy'] for level in ['subclass','order','superfamily','family','genus','species']])

        if current_acc > best_val_acc:
            best_val_acc = current_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        avg_train_loss = running_loss / len(train_loader)
        print(f"\n[Stage {model.curriculum_stage}] Epoch {epoch+1}/{config['epochs']} | "
              f"Train Loss: {avg_train_loss:.4f} | Val Acc (mean of subclass,order,superfamily,family,genus,species): {current_acc:.4f}")
        print("Validation Metrics:")
        for level in ['subclass','order','superfamily','family','genus','species']:
            print(f"- {level.capitalize()}: Acc={val_metrics[level]['accuracy']:.4f} | F1={val_metrics[level]['f1']:.4f}")
        print("--------------------------")

    # 加载最佳模型
    model.load_state_dict(torch.load(best_model_path))
    print(f"\n=== Multimodal Contrastive Training (Stage {model.curriculum_stage}) Completed ===")
    return model




