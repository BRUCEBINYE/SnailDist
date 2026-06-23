
import pandas as pd

# 读取预测文件（CSV格式）
predict_df = pd.read_csv('/data1/yebin/SnailDist/run_comparison/multiBarcodes_p_k2p_distance/multiBarcodes_k2p_assign_results.csv')

# 读取标签文件（TSV格式，注意分隔符为制表符）
label_df = pd.read_csv('/data1/yebin/0.2_Species/SnailBaLLsp-v1.0/data/Case_Study_Gastropoda/Seq_Labels_COI_df.txt', sep='\t')

# 提取需要的列
predict_sub = predict_df[['query_id', 'level', 'predicted_id']].copy()
label_sub = label_df[['Index', 'subclass', 'order', 'superfamily', 'family', 'genus', 'species']].copy()

# 合并预测与真实标签（按 query_id = Index）
merged = predict_sub.merge(label_sub, left_on='query_id', right_on='Index', how='left')

# 定义层级映射
levels = ['subclass', 'order', 'superfamily', 'family', 'genus', 'species']

# 存储准确率结果
accuracy_results = {}

for level in levels:
    # 筛选当前层级的数据
    level_data = merged[merged['level'] == level].copy()
    # 真实标签列名
    true_col = level
    # 预测列
    pred_col = 'predicted_id'
    
    # 总样本数
    total = len(level_data)
    # 正确预测数
    correct = (level_data[pred_col] == level_data[true_col]).sum()
    accuracy = correct / total if total > 0 else 0
    accuracy_results[level] = (correct, total, accuracy)

# 输出结果
print("分类层级准确率统计：")
print(f"{'Level':<12} {'Correct':<8} {'Total':<8} {'Accuracy':<10}")
for level in levels:
    cor, tot, acc = accuracy_results[level]
    print(f"{level:<12} {cor:<8} {tot:<8} {acc:.2%}")

