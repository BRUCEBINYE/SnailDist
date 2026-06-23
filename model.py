

import numpy as np
import pandas as pd

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from mamba_ssm import Mamba




# Dynamic Multi Granular Hierarchical Network
class DMGHAN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mamba = Mamba(
            d_model=config["mamba_config"]["d_model"],
            d_state=16,
            d_conv=4,
            expand=2
        )
        self.input_proj = nn.Linear(config["embed_dim"], config["mamba_config"]["d_model"])
        
        self.attention_layers = nn.ModuleDict({
            level: nn.MultiheadAttention(
                embed_dim=256,
                num_heads=config["attention_heads"],
                dropout=0.1
            ) for level in ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']
        })
        
        self.gates = nn.ModuleDict({
            f'gate_{i}': nn.Sequential(
                nn.Linear(256*2, 256),
                nn.Sigmoid()
            ) for i in range(5)
        })
        
        self.classifiers = nn.ModuleDict({
            level: nn.Linear(256, config["n_classes"][i])
            for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species'])
        })

    def forward(self, x):
        x = self.input_proj(x)
        seq_features = self.mamba(x)
        pooled = seq_features.mean(dim=1)
        
        hierarchy_features = {}
        for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
            if i == 0:
                attn_out, _ = self.attention_layers[level](pooled.unsqueeze(0), pooled.unsqueeze(0), pooled.unsqueeze(0))
                hierarchy_features[level] = attn_out.squeeze(0)
            else:
                prev_level = list(self.attention_layers.keys())[i-1]
                prev_feat = hierarchy_features[prev_level]
                gate = self.gates[f'gate_{i-1}'](torch.cat([prev_feat, pooled], dim=-1))
                fused_feat = gate * prev_feat + (1 - gate) * pooled
                attn_out, _ = self.attention_layers[level](fused_feat.unsqueeze(0), fused_feat.unsqueeze(0), fused_feat.unsqueeze(0))
                hierarchy_features[level] = attn_out.squeeze(0)
        
        return {level: self.classifiers[level](hierarchy_features[level]) for level in hierarchy_features}


# Hierarchical loss function
#class HierarchicalLoss(nn.Module):
#    def __init__(self, weights=[1.2, 1.0, 0.8, 0.6, 0.4, 0.2]):
#        super().__init__()
#        self.weights = weights
#        self.ce = nn.CrossEntropyLoss()
#        
#    def forward(self, outputs, targets):
#        return sum(self.weights[i] * self.ce(outputs[level], targets[level]) 
#                   for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']))


class HierarchicalLoss(nn.Module):
    def __init__(self, weights=[1.2, 1.0, 0.8, 0.6, 0.4, 0.2], temperature=2.0):
        super().__init__()
        self.weights = weights
        self.temperature = temperature
        self.ce = nn.CrossEntropyLoss()
        
    def forward(self, outputs, targets):
        total_loss = 0.0
        for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
            logits = outputs[level] / self.temperature   # 关键：温度缩放
            loss = self.ce(logits, targets[level])
            total_loss += self.weights[i] * loss
        return total_loss


class MultimodalFusionLayer(nn.Module):
    def __init__(self, input_dim=768*6, hidden_dim=256):
        super().__init__()
        self.fusion_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        
    def forward(self, modal_embeddings):
        # modal_embeddings: dict {modal_name: tensor}
        concatenated = torch.cat([emb for emb in modal_embeddings.values()], dim=-1)
        return self.fusion_net(concatenated)



class CurriculumDMGHAN(DMGHAN):
    def __init__(self, config, curriculum_stage=0):
        super().__init__(config)
        self.curriculum_stage = curriculum_stage
        del self.input_proj
        
        # COI Projection Layer: 768 -> 256
        self.coi_projector = nn.Linear(768, config["mamba_config"]["d_model"])
        
        if curriculum_stage > 0:
            # Other modal projection layers: 768 -> 256
            self.modal_projectors = nn.ModuleDict({
                modal: nn.Linear(768, config["mamba_config"]["d_model"])
                for modal in ['rn16s', 'h3', 'rn18s', 'its1', 'its2']
            })  
            # Fusion Gate Network: 256*6 -> 6
            self.fusion_gate = nn.Sequential(
                nn.Linear(config["mamba_config"]["d_model"] * 6, 6),
                nn.Softmax(dim=-1)
            )
        
    
    def forward(self, x):
        if self.curriculum_stage == 0:
            coi_emb = self.coi_projector(x['embeds']['coi'])
            fused = coi_emb
        else:
            projected = {
                'coi': self.coi_projector(x['embeds']['coi']),
                'rn16s': self.modal_projectors['rn16s'](x['embeds']['rn16s']),
                'h3': self.modal_projectors['h3'](x['embeds']['h3']),
                'rn18s': self.modal_projectors['rn18s'](x['embeds']['rn18s']),
                'its1': self.modal_projectors['its1'](x['embeds']['its1']),
                'its2': self.modal_projectors['its2'](x['embeds']['its2'])
            }

            # Perform average pooling on each modality
            pooled_features = {modal: feat.mean(dim=1) for modal, feat in projected.items()}
        
            # Features after splicing pooling
            concated = torch.cat(list(pooled_features.values()), dim=-1)
        
            # Generate weights
            weights = self.fusion_gate(concated)
        
            # Weighted fusion: weighted sum of sequence features of each modality
            fused = sum(
                weight.unsqueeze(-1).unsqueeze(-1) * feat
                for weight, feat in zip(weights.unbind(-1), projected.values())
            )
    
        # Input features into Mamba module
        seq_features = self.mamba(fused)  # The input dimension should be (B, seq_len, d_model)
        pooled = seq_features.mean(dim=1)
        

        hierarchy_features = {}
        for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
            if i == 0:
                attn_out, _ = self.attention_layers[level](pooled.unsqueeze(0), pooled.unsqueeze(0), pooled.unsqueeze(0))
                hierarchy_features[level] = attn_out.squeeze(0)
            else:
                prev_level = list(self.attention_layers.keys())[i-1]
                prev_feat = hierarchy_features[prev_level]
                gate = self.gates[f'gate_{i-1}'](torch.cat([prev_feat, pooled], dim=-1))
                fused_feat = gate * prev_feat + (1 - gate) * pooled
                attn_out, _ = self.attention_layers[level](fused_feat.unsqueeze(0), fused_feat.unsqueeze(0), fused_feat.unsqueeze(0))
                hierarchy_features[level] = attn_out.squeeze(0)
        
        return {level: self.classifiers[level](hierarchy_features[level]) for level in hierarchy_features}







class CurriculumDMGHANmae(DMGHAN):
    def __init__(self, config, curriculum_stage=0):
        super().__init__(config)
        self.curriculum_stage = curriculum_stage
        del self.input_proj  # Ensure the removal of the original inputsproj layer
        
        # COI Fusion Module
        self.coi_fusion = nn.Sequential(
            nn.Linear(config["mamba_config"]["d_model"] * 2,  # The concat of COI + COI_MAE
                     config["mamba_config"]["d_model"]),
            nn.ReLU(),
            nn.LayerNorm(config["mamba_config"]["d_model"])
        )
        
        self.coi_projector = nn.Linear(768, config["mamba_config"]["d_model"])
        self.coi_MAE_projector = nn.Linear(768, config["mamba_config"]["d_model"])
        
        if curriculum_stage > 0:
            # Projector of other mode: 768 -> 256
            self.modal_projectors = nn.ModuleDict({
                modal: nn.Linear(768, config["mamba_config"]["d_model"])
                for modal in ['rn16s', 'h3', 'rn18s', 'its1', 'its2']
            })  
            # Fusion Gate Network: 256*7 -> 7
            self.fusion_gate = nn.Sequential(
                nn.Linear(config["mamba_config"]["d_model"] * 7, 7),
                nn.Softmax(dim=-1)
            )
        
    
    def forward(self, x, return_features=False):
        if self.curriculum_stage == 0:
            # Stage 0: COI + COI_MAE modal fusion
            coi_main = self.coi_projector(x['embeds']['coi'])  # [B, 12, 256]
            coi_MAE = self.coi_MAE_projector(x['embeds']['coi_MAE'])  # [B, 768] -> [B, 256]
        
            # Expand auxiliary features to match sequence length
            coi_MAE_expanded = coi_MAE.unsqueeze(1).expand(-1, 12, -1)  # [B, 12, 256]
        
            # Fusing features
            fused_coi = torch.cat([coi_main, coi_MAE_expanded], dim=-1)  # [B, 12, 512]
            fused = self.coi_fusion(fused_coi)  # [B, 12, 256]
        else:
            # COI
            coi_main = self.coi_projector(x['embeds']['coi'])  # [B, 12, 256]
            # COI_MAE
            coi_MAE = self.coi_MAE_projector(x['embeds']['coi_MAE'])  # [B, 768] -> [B, 256]
            coi_MAE_expanded = coi_MAE.unsqueeze(1).expand(-1, 12, -1)  # [B, 12, 256]

            # Other modes
            projected = {
                'coi': coi_main,
                'coi_MAE': coi_MAE_expanded,
                'rn16s': self.modal_projectors['rn16s'](x['embeds']['rn16s']),
                'h3': self.modal_projectors['h3'](x['embeds']['h3']),
                'rn18s': self.modal_projectors['rn18s'](x['embeds']['rn18s']),
                'its1': self.modal_projectors['its1'](x['embeds']['its1']),
                'its2': self.modal_projectors['its2'](x['embeds']['its2'])
            }

            # Perform average pooling on each modality (along the sequence dimension)
            pooled_features = {modal: feat.mean(dim=1) for modal, feat in projected.items()}
        
            # Features after pooling[batch, 256*7]
            concated = torch.cat([
                pooled_features['coi'],
                pooled_features['coi_MAE'],
                pooled_features['rn16s'],
                pooled_features['h3'],
                pooled_features['rn18s'],
                pooled_features['its1'],
                pooled_features['its2']
            ],dim=-1)
        
            # weights [batch, 7]
            weights = self.fusion_gate(concated)  # shape: (B, 7)
        
            # Weighted fusion: weighted sum of sequence features of each modality
            fused = sum(
                weight.unsqueeze(-1).unsqueeze(-1) * projected[modal]  # weight shape [B,1,1], featshape [B,12,256]
                for weight, modal in zip(weights.unbind(-1), ['coi', 'coi_MAE', 'rn16s', 'h3', 'rn18s', 'its1', 'its2'])
            )
    
        # Ensure that the input Mamba is a 3D tensor
        #print(f"Mamba input shape: {fused.shape}")  # must be (B, 12, 256)
        # input into Mamba module
        seq_features = self.mamba(fused)  #  (B, seq_len, d_model)
        pooled = seq_features.mean(dim=1)
        

        hierarchy_features = {}
        for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
            if i == 0:
                attn_out, _ = self.attention_layers[level](pooled.unsqueeze(0), pooled.unsqueeze(0), pooled.unsqueeze(0))
                hierarchy_features[level] = attn_out.squeeze(0)
            else:
                prev_level = list(self.attention_layers.keys())[i-1]
                prev_feat = hierarchy_features[prev_level]
                gate = self.gates[f'gate_{i-1}'](torch.cat([prev_feat, pooled], dim=-1))
                fused_feat = gate * prev_feat + (1 - gate) * pooled
                attn_out, _ = self.attention_layers[level](fused_feat.unsqueeze(0), fused_feat.unsqueeze(0), fused_feat.unsqueeze(0))
                hierarchy_features[level] = attn_out.squeeze(0)
        
        #return {level: self.classifiers[level](hierarchy_features[level]) for level in hierarchy_features}
        outputs = {level: self.classifiers[level](hierarchy_features[level]) for level in hierarchy_features}
        if return_features:
            return outputs, hierarchy_features
        else:
            return outputs



class HierarchicalContrastiveLoss(nn.Module):
    """
    层级对比损失，分别对每个层级（目、科、属）计算监督对比损失。
    仅对样本数充足的类别进行计算，避免噪声。
    """
    def __init__(self, temperature=0.07, min_samples_per_class=10):
        super().__init__()
        self.temperature = temperature
        self.min_samples_per_class = min_samples_per_class

    def forward(self, features_dict, labels_dict, valid_classes_dict):
        """
        features_dict: dict, key='order'/'family'/'genus', value=tensor (batch, feature_dim)
        labels_dict: dict, key=level, value=tensor (batch,) with class indices
        valid_classes_dict: dict, key=level, value=set of class indices that have enough samples
        """
        total_loss = 0.0
        count_levels = 0

        for level in ['order', 'family', 'genus']:
            if level not in features_dict or level not in labels_dict:
                continue

            feat = features_dict[level]          # (batch, dim)
            labels = labels_dict[level]          # (batch,)
            valid_classes = valid_classes_dict.get(level, set())

            # 仅保留有效类别样本
            mask = torch.isin(labels, torch.tensor(list(valid_classes), device=labels.device))
            if not mask.any():
                continue

            feat = feat[mask]
            labels = labels[mask]
            batch_size = feat.size(0)

            if batch_size < 2:
                continue

            # 归一化特征
            feat_norm = nn.functional.normalize(feat, dim=1)

            # 计算相似度矩阵
            sim_matrix = torch.matmul(feat_norm, feat_norm.T) / self.temperature

            # 构建正样本 mask
            labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)   # (batch, batch)
            # 排除自身
            diag_mask = torch.eye(batch_size, dtype=torch.bool, device=labels.device)
            pos_mask = labels_eq & ~diag_mask

            # 负样本 mask
            neg_mask = ~labels_eq

            # 正样本对数量
            if not pos_mask.any():
                continue

            # 计算分子：每个样本的正样本对的 exp(sim) 之和
            exp_sim = torch.exp(sim_matrix)
            pos_sum = (exp_sim * pos_mask).sum(dim=1)

            # 分母：所有负样本 exp(sim) 之和（不包括正样本？标准监督对比损失分母包含正样本，但通常分母包含所有样本，包括正样本）
            # 这里采用标准公式：分子 / (分母 + 分子)，分母包含正样本
            denom = (exp_sim * (~diag_mask)).sum(dim=1)   # 排除自身，包含正负

            loss_i = -torch.log(pos_sum / denom)
            loss_i = loss_i[loss_i.isfinite()]
            if len(loss_i) > 0:
                total_loss += loss_i.mean()
                count_levels += 1

        return total_loss / max(1, count_levels)