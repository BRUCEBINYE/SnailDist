
import numpy as np
import pandas as pd

import torch
import os
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split, KFold
import itertools

# 导入你的模型和训练函数（根据实际路径调整）
from model import CurriculumDMGHANmae
from addMAEtest import load_test_labels, FixedMultiModalTesterMAE
from addMAEtrain import *
from addMAEtrainTuning import *
from dataset import MultiModalCOIDataset
from train import HierarchicalLoss   # 或直接从 model 导入

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")




# ==================== SnailBaLLsp 训练集 ====================
# 原 SnailBaLLsp 训练集(含 val 和 testing ) full_data

def preprocess_labels(lbs_df, n_classes_list):
    for i, level in enumerate(['subclass', 'order', 'superfamily', 'family', 'genus', 'species']):
        # Convert tags to 0-based integer encoding
        lbs_df[level] = lbs_df[level].astype('category').cat.codes
        # Verify label range
        max_label = lbs_df[level].max()
        min_label = lbs_df[level].min()
        n_class = n_classes_list[i]
        assert max_label < n_class and min_label >= 0, \
            f"Error: {level}level range[{min_label}, {max_label}]exceeds the categoriy number{n_class}"
    #return lbs_df
    return [
        lbs_df['subclass'].values,
        lbs_df['order'].values,
        lbs_df['superfamily'].values,
        lbs_df['family'].values,
        lbs_df['genus'].values,
        lbs_df['species'].values
    ]

def replace_nan(x):
    # Determine whether it is a scalar NaN (non array)
    if isinstance(x, float) and pd.isna(x):
        return np.zeros((12, 768))
    else:
        return x


# -------------------- 0. Align multimodal sequence embedding --------------------
def align_multimodal_data(coi_emb, coi_MAE_emb, coi_index, 
                            rn16s_emb, rn16s_index, 
                            h3_emb, h3_index, 
                            rn18s_emb, rn18s_index, 
                            its1_emb, its1_index, 
                            its2_emb, its2_index, 
                            labels):
    # Merge the embedded data and index of each modality into a DataFrame
    coi_df = pd.DataFrame({'index': coi_index, 'emb': list(coi_emb), 'emb_MAE': list(coi_MAE_emb)})
    rn16s_df = pd.DataFrame({'index': rn16s_index, 'emb': list(rn16s_emb)})
    h3_df = pd.DataFrame({'index': h3_index, 'emb': list(h3_emb)})
    rn18s_df = pd.DataFrame({'index': rn18s_index, 'emb': list(rn18s_emb)})
    its1_df = pd.DataFrame({'index': its1_index, 'emb': list(its1_emb)})
    its2_df = pd.DataFrame({'index': its2_index, 'emb': list(its2_emb)})

    labels_df = pd.DataFrame({
        'index': coi_index,  # Using COI index as a base
        'subclass': labels[0],
        'order': labels[1],
        'superfamily': labels[2],
        'family': labels[3],
        'genus': labels[4],
        'species': labels[5]
    })
    
    # Merge data from other modalities with COI data
    merged_df = coi_df.merge(rn16s_df, on='index', how='left', suffixes=('_coi', '_rn16s'))
    merged_df = merged_df.merge(h3_df, on='index', how='left', suffixes=('_rn16s', '_h3'))
    merged_df = merged_df.merge(rn18s_df, on='index', how='left', suffixes=('_h3', '_rn18s'))
    merged_df = merged_df.merge(its1_df, on='index', how='left', suffixes=('_rn18s', '_its1'))
    merged_df = merged_df.merge(its2_df, on='index', how='left', suffixes=('_its1', '_its2'))
    
    # Handle missing values, such as filling with zeros
    merged_df['emb_rn16s'] = merged_df['emb_rn16s'].apply(replace_nan)
    merged_df['emb_h3'] = merged_df['emb_h3'].apply(replace_nan)
    merged_df['emb_rn18s'] = merged_df['emb_rn18s'].apply(replace_nan)
    merged_df['emb_its1'] = merged_df['emb_its1'].apply(replace_nan)
    merged_df['emb_its2'] = merged_df['emb_its2'].apply(replace_nan)
    
    # Merge labels
    final_df = merged_df.merge(labels_df, on='index', how='left')
    
    # Extract aligned data
    aligned_coi = np.stack(final_df['emb_coi'].values)
    aligned_coi_MAE = np.stack(final_df['emb_MAE'].values)
    aligned_rn16s = np.stack(final_df['emb_rn16s'].values)
    aligned_h3 = np.stack(final_df['emb_h3'].values)
    aligned_rn18s = np.stack(final_df['emb_rn18s'].values)
    aligned_its1 = np.stack(final_df['emb_its1'].values)
    aligned_its2 = np.stack(final_df['emb_its2'].values)
    aligned_labels = {
        'subclass': final_df['subclass'].values,
        'order': final_df['order'].values,
        'superfamily': final_df['superfamily'].values,
        'family': final_df['family'].values,
        'genus': final_df['genus'].values,
        'species': final_df['species'].values
    }
    
    return aligned_coi, aligned_coi_MAE, aligned_rn16s, aligned_h3, aligned_rn18s, aligned_its1, aligned_its2, aligned_labels


def build_name_mapping(df, id_col, name_col):
    """从 DataFrame 构建 id -> name 的映射"""
    mapping = {}
    for _, row in df.iterrows():
        if pd.notna(row[id_col]) and pd.notna(row[name_col]):
            # 确保 id 是整数类型
            mapping[int(row[id_col])] = str(row[name_col])
    return mapping



coi_MAE_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/BarcodeMAE/train_BarcodeMAE_embedding.npy")

coi_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Augmented_76577_All_used_Gastropoda_seqs_Taxinomy_sequences/cls_embedding.npy")
coi_index = np.array([i for i in range(coi_emb.shape[0])])

rn16s_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Augmented_Other_Marker_16S_sequences/cls_embedding.npy")
rn16s_index = pd.read_csv("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Train_Val_Test/Augmented_Other_Marker_16S.txt", sep="\t")['Index'].values

h3_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Augmented_Other_Marker_H3_sequences/cls_embedding.npy")
h3_index = pd.read_csv("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Train_Val_Test/Augmented_Other_Marker_H3.txt", sep="\t")['Index'].values

rn18s_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Augmented_Other_Marker_18S_sequences/cls_embedding.npy")
rn18s_index = pd.read_csv("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Train_Val_Test/Augmented_Other_Marker_18S.txt", sep="\t")['Index'].values

its1_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Augmented_Other_Marker_ITS1_sequences/cls_embedding.npy")
its1_index = pd.read_csv("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Train_Val_Test/Augmented_Other_Marker_ITS1.txt", sep="\t")['Index'].values

its2_emb = np.load("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Augmented_Other_Marker_ITS2_sequences/cls_embedding.npy")
its2_index = pd.read_csv("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Train_Val_Test/Augmented_Other_Marker_ITS2.txt", sep="\t")['Index'].values

dfl = pd.read_csv("/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Train_Val_Test/Augmented_76577_All_used_Gastropoda_seqs_Taxinomy_LabelSpecies.txt", sep="\t")
labels = dfl[['subclass', 'order', 'superfamily', 'family', 'genus', 'species']]
labels = preprocess_labels(labels, [2, 24, 103, 354, 2753, 11295])


# 构建名称映射（原始 dfl 中包含 Order, Family, Genus 等列，注意列名大小写）
subclass_name_map = build_name_mapping(dfl, 'subclass', 'Subclass')
order_name_map = build_name_mapping(dfl, 'order', 'Order')
superfamily_name_map = build_name_mapping(dfl, 'superfamily', 'Superfamily')
family_name_map = build_name_mapping(dfl, 'family', 'Family')
genus_name_map = build_name_mapping(dfl, 'genus', 'Genus')
species_name_map = build_name_mapping(dfl, 'species', 'Species')
print(f"Order names: {len(order_name_map)} entries")
print(f"Family names: {len(family_name_map)} entries")
print(f"Genus names: {len(genus_name_map)} entries")


# Align the data
aligned_coi, aligned_coi_MAE, aligned_rn16s, aligned_h3, aligned_rn18s, aligned_its1, aligned_its2, aligned_labels = align_multimodal_data(
                            coi_emb, coi_MAE_emb, coi_index, 
                            rn16s_emb, rn16s_index, 
                            h3_emb, h3_index, 
                            rn18s_emb, rn18s_index, 
                            its1_emb, its1_index, 
                            its2_emb, its2_index, 
                            labels)

    
# Using all data, not to make testing partitioning
all_indices = np.arange(len(aligned_coi))

# Create a complete dataset that includes all modalities
full_dataset = MultiModalCOIDataset(
    embeddings_dict={
        'coi': torch.FloatTensor(aligned_coi),
        'coi_MAE': torch.FloatTensor(aligned_coi_MAE),
        'rn16s': torch.FloatTensor(aligned_rn16s),
        'h3': torch.FloatTensor(aligned_h3),
        'rn18s': torch.FloatTensor(aligned_rn18s),
        'its1': torch.FloatTensor(aligned_its1),
        'its2': torch.FloatTensor(aligned_its2)
    },
    labels=[
        torch.LongTensor(aligned_labels['subclass']),
        torch.LongTensor(aligned_labels['order']),
        torch.LongTensor(aligned_labels['superfamily']),
        torch.LongTensor(aligned_labels['family']),
        torch.LongTensor(aligned_labels['genus']),
        torch.LongTensor(aligned_labels['species'])
    ]
)


# Using all data
trainval_dataset = torch.utils.data.Subset(full_dataset, all_indices)

# Organize data format
full_data = {
    'coi': torch.stack([trainval_dataset[i]['embeds']['coi'] for i in range(len(trainval_dataset))]),
    'coi_MAE': torch.stack([trainval_dataset[i]['embeds']['coi_MAE'] for i in range(len(trainval_dataset))]),
    'rn16s': torch.stack([trainval_dataset[i]['embeds']['rn16s'] for i in range(len(trainval_dataset))]),
    'h3': torch.stack([trainval_dataset[i]['embeds']['h3'] for i in range(len(trainval_dataset))]),
    'rn18s': torch.stack([trainval_dataset[i]['embeds']['rn18s'] for i in range(len(trainval_dataset))]),
    'its1': torch.stack([trainval_dataset[i]['embeds']['its1'] for i in range(len(trainval_dataset))]),
    'its2': torch.stack([trainval_dataset[i]['embeds']['its2'] for i in range(len(trainval_dataset))]),
    'labels': [
        torch.stack([trainval_dataset[i]['labels']['subclass'] for i in range(len(trainval_dataset))]),
        torch.stack([trainval_dataset[i]['labels']['order'] for i in range(len(trainval_dataset))]),
        torch.stack([trainval_dataset[i]['labels']['superfamily'] for i in range(len(trainval_dataset))]),
        torch.stack([trainval_dataset[i]['labels']['family'] for i in range(len(trainval_dataset))]),
        torch.stack([trainval_dataset[i]['labels']['genus'] for i in range(len(trainval_dataset))]),
        torch.stack([trainval_dataset[i]['labels']['species'] for i in range(len(trainval_dataset))])
    ]
}
print(f"Original training samples: {len(full_data['coi'])}")

#torch.save(full_data, "/data1/yebin/SnailDist/data/TrainValTest_data_SnailBaLLsp.pt")



# ==================== SnailBaLLsp 独立测试集 ====================

# 独立测试集数据路径（与 add_MAE_run_test_independent.py 中一致）
INDEPENDENT_DATA = {
    'label_file': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Independent/Indep_3146_samples/Indpendent_3146_samples_fulllabels_Labels.txt",
    'coi_emb': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Indep_3146_samples/Independent_unseen_3146_sequences/cls_embedding.npy",
    'coi_MAE_emb': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/BarcodeMAE/unseen_BarcodeMAE_embedding.npy",
    'rn16s_emb': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Indep_3146_samples/Indep_3146_samples_Other_Markers_16S_3146_index_INDP_sequences/cls_embedding.npy",
    'rn16s_index': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Independent/Indep_3146_samples/Other_Markers_16S_3146_index_INDP_labels.txt",
    'h3_emb': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Indep_3146_samples/Indep_3146_samples_Other_Markers_H3_3146_index_INDP_sequences/cls_embedding.npy",
    'h3_index': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Independent/Indep_3146_samples/Other_Markers_H3_3146_index_INDP_labels.txt",
    'its2_emb': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/embedding/ERNIE-RNA/Indep_3146_samples/Indep_3146_samples_Other_Markers_ITS2_3146_index_INDP_sequences/cls_embedding.npy",
    'its2_index': "/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/data_Independent/Indep_3146_samples/Other_Markers_ITS2_3146_index_INDP_labels.txt",
}


# ==================== 1. 加载原始训练集 ====================
print("Loading original training data...")
#full_data = full_data
print(f"Original training samples: {len(full_data['coi'])}")

# ==================== 2. 加载独立测试集并转换为 full_data 格式 ====================
print("Loading independent test set...")
def load_independent_as_full_data(data_config, class_counts):
    """将独立测试集转换为与 full_data 相同的字典格式"""
    # 加载标签
    label_arrays = load_test_labels(data_config['label_file'], class_counts)
    coi_emb = np.load(data_config['coi_emb'])
    coi_MAE_emb = np.load(data_config['coi_MAE_emb'])
    coi_index = np.arange(coi_emb.shape[0])
    test_data = {
        'coi': {'embeddings': coi_emb, 'index': coi_index},
        'coi_MAE': {'embeddings': coi_MAE_emb, 'index': coi_index}
    }
    # 其他模态
    for modal in ['rn16s', 'h3', 'rn18s', 'its1', 'its2']:
        emb_key = f"{modal}_emb"
        idx_key = f"{modal}_index"
        if emb_key in data_config and os.path.exists(data_config[emb_key]):
            emb = np.load(data_config[emb_key])
            if idx_key in data_config and os.path.exists(data_config[idx_key]):
                idx_df = pd.read_csv(data_config[idx_key], sep='\t')
                if 'Index' in idx_df.columns:
                    modal_index = idx_df['Index'].values
                else:
                    modal_index = idx_df.iloc[:,0].values
                test_data[modal] = {'embeddings': emb, 'index': modal_index}
            else:
                test_data[modal] = {'embeddings': emb, 'index': np.arange(len(emb))}
    # 手动对齐（使用 COI 索引）
    modal_shapes = {
        'coi': (12, 768), 'coi_MAE': (768,),
        'rn16s': (12, 768), 'h3': (12, 768), 'rn18s': (12, 768),
        'its1': (12, 768), 'its2': (12, 768)
    }
    def align_test_data_manual(data_dict, modal_shapes):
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
    aligned_emb = align_test_data_manual(test_data, modal_shapes)
    # 创建 full_data 格式的字典
    full_data = {
        'coi': torch.FloatTensor(aligned_emb['coi']),
        'coi_MAE': torch.FloatTensor(aligned_emb['coi_MAE']),
        'rn16s': torch.FloatTensor(aligned_emb['rn16s']),
        'h3': torch.FloatTensor(aligned_emb['h3']),
        'rn18s': torch.FloatTensor(aligned_emb['rn18s']),
        'its1': torch.FloatTensor(aligned_emb['its1']),
        'its2': torch.FloatTensor(aligned_emb['its2']),
        'labels': [
            torch.LongTensor(label_arrays[0]),
            torch.LongTensor(label_arrays[1]),
            torch.LongTensor(label_arrays[2]),
            torch.LongTensor(label_arrays[3]),
            torch.LongTensor(label_arrays[4]),
            torch.LongTensor(label_arrays[5])
        ]
    }
    return full_data

# 导入 pandas 用于读取索引文件
full_data_Indptest = load_independent_as_full_data(INDEPENDENT_DATA, base_config['n_classes'])
print(f"Independent test samples: {len(full_data_Indptest['coi'])}")

# ==================== 3. 合并数据 ====================
print("Merging datasets...")
merged_data = {}
for key in full_data.keys():
    if key == 'labels':
        # 合并六个标签列表
        merged_labels = []
        for i in range(6):
            merged_labels.append(torch.cat([full_data['labels'][i], full_data_Indptest['labels'][i]], dim=0))
        merged_data['labels'] = merged_labels
    else:
        # 合并嵌入
        merged_data[key] = torch.cat([full_data[key], full_data_Indptest[key]], dim=0)

print(f"Total samples after merge: {len(merged_data['coi'])}")

#print("\n=== Debugging merged_data ===")
#for key, val in merged_data.items():
#    if key == 'labels':
#        for i, lbl in enumerate(val):
#            print(f"  labels[{i}]: type={type(lbl)}, shape={lbl.shape}")
#    else:
#        print(f"  {key}: type={type(val)}, shape={val.shape}")

merged_data['class_names'] = {
    'subclass': subclass_name_map,
    'order': order_name_map,
    'superfamily': superfamily_name_map,
    'family': family_name_map,
    'genus': genus_name_map,
    'species': species_name_map
}
print(merged_data['class_names']['order'][15]) 
print(merged_data['class_names']['superfamily'][25]) 

torch.save(merged_data, "/data1/yebin/SnailDist/data/TrainValTestIndptest_data_SnailBaLLsp.pt")


