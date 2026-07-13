# SnailDist
SnailDist uses deep features extracted by [SnailBaLLsp](https://github.com/BRUCEBINYE/SnailBaLLsp) to build an interpretable reference for species identification and provide supporting for taxonomy revision. SnailDist does not rely on properties specific to a group such as Gastropoda, and is transferable to any group with sufficient barcode data with providing interpretable, reproducible evidence to assist taxonomic revision.

## Device
We recommend running SnailBaLLsp with a GPU like NVIDIA GeForce RTX 3090, etc.

## Download
```shell
git clone https://github.com/BRUCEBINYE/SnailDist.git
cd SnailDist
```

## Environment

The environment required for SnailDist is the same as that for [SnailBaLLsp](https://github.com/BRUCEBINYE/SnailBaLLsp). Please refer to its documentation for setup instructions.


## Training

### Dataset

SnailDist is trained on the same framework as SnailBaLLsp. To make full use of all available Gastropoda barcode data, we merged the SnailBaLLsp training set and the independent test set into a new training set. The script `01_merge_data.py` performs this merging. The embeddings of the final training set are saved as `TrainValTest_data_SnailBaLLsp.pt`.

If you plan to use new training data for SnailDist, ensure that the new data includes at least two COI modalities: the RNA secondary structure embedding from ERNIE‑RNA and the COI barcoding embedding from BarcodeMAE. For details on generating these embeddings, refer to the Tips section of [SnailBaLLsp](https://github.com/BRUCEBINYE/SnailBaLLsp).


### Fine-tuning

You need to fully fine‑tune the pre‑trained SnailBaLLsp model on the new training dataset. For example, we used the pre‑trained SnailBaLLsp (RNA+DNA) model `addMAE_stage2_multimodal_fulltuning_BestMeanAcc.pt`. The script `02_finetune.py` provides an example implementation.


## Construction of reference database

After fine‑tuning, use the fine‑tuned model to build a deep‑feature‑based reference database from the new training set. The script `03_build_reference_db.py` demonstrates this process. You can customize the paths to your data and model within the script.

## Taxonomic classification

We provide an example using the `Case_Study_Gastropoda` dataset from [SnailBaLLsp](https://github.com/BRUCEBINYE/SnailBaLLsp) to perform classification based on the reference database. Remember to modify the reference database path in `04_taxonomic_assigner.py` before running.

```shell
python 04_taxonomic_assigner.py \
  --coi_emb /SnailBaLLsp-v1.0/data/Case_Study_Gastropoda/Seq_Labels_COI_df_SEQUENCE/cls_embedding.npy \
  --coi_mae_emb /SnailBaLLsp-v1.0/data/Case_Study_Gastropoda/unseen_BarcodeMAE_embedding_species.npy \
  --label_file /SnailBaLLsp-v1.0/data/Case_Study_Gastropoda/Seq_Labels_COI_df.txt \
  --output_csv deepfeature_singleCOI_prediction.csv
```

## Taxonomy validation

If you wish to validate or evaluate how well a set of samples fits into a given taxonomic category, use `05_evaluate_class_membership.py`. For instance, you can check whether a newly sequenced COI barcode is assigned to a particular family or genus by setting the `--level` argument.

```shell
python 05_evaluate_class_membership.py \
  --coi_emb /path/to/single_coi.npy \
  --coi_mae_emb /path/to/single_coi_mae.npy \
  --level genus --name "Sinotaia" \
  --model_path /path/to/model.pt \
  --db_path /path/to/reference_db.pkl \
  --output single_COI_results.csv

python 05_evaluate_class_membership.py \
    --coi_emb /path/to/coi_batch.npy \
    --coi_mae_emb /path/to/coi_mae_batch.npy \
    --rn16s_emb /path/to/rn16s_batch.npy \
    --rn16s_index /path/to/rn16s_index.txt \
    --level family --name "Enidae" \
    --model_path /path/to/model.pt \
    --db_path /path/to/reference_db.pkl \
    --output multibarcode_results.csv
```

## Adaptive threshold optimization for classification

SnailDist uses a data‑driven optimization strategy to define a customized threshold for each taxonomic unit. For each class, the optimal threshold is selected under the constraint that the false acceptance rate (*FAR*) does not exceed 0.05, aiming to maximize the inclusion of true members while limiting the proportion of false members to an acceptable level. Use `07_optimize_thresholds_from_reference.py` to generate the final database with optimized thresholds.

```shell
python 07_optimize_thresholds_from_reference.py \
  --reference_db /path/to/reference_db.pkl \
  --output_csv optimized_thresholds.csv \
  --far_limit 0.05 \
  --neg_samples 5000 \
  --update_db \
  --output_db /path/to/reference_db_final_with_optimized.pkl \
```

## Distance calculation

SnailDist can also compute genetic distances between two taxonomic groups. You can specify the groups of interest and calculate both within‑class and between‑class distances using `06_compare_categories.py`.

```shell
python 06_compare_categories.py \
  --level genus --name1 "Margarya" \--name2 "Cipangopaludina" \
  --db_path /path/to/reference_db_final_with_optimized.pkl \
  --group_name "Viviparidae"
```

## Candidate merged genus pairs

For each family, we calculate the ratio of the inter‑genus centroid distance to the maximum of the two genera’s P95 values, using the reference database that already contains optimized per‑class thresholds. A low percentile (e.g., 1%) of the distribution of these ratios within the family is then taken as an adaptive threshold to screen for genus pairs that may be candidates for merging. 

```shell
cd analyses

python 02_possible_merge_patient_adaptive.py \
--reference_db /path/to/reference_db_final_with_optimized.pkl \
--output_csv /path/to/adaptive_merge_candidates_genus_P1.csv \
--level genus \
--parent_level family \
--percentile_thresh 1 \
--skip_parents_with_lt 2
```

## Candidate split genus

For each family (parent_level), we use the reference database that already contains within‑class P95 distances for all genera. Within each family, we examine the distribution of the P95 values across its genera and take a high percentile (e.g., 99%) as the anomaly threshold for that family. Any genus whose P95 exceeds this threshold is flagged as a candidate for splitting. 

```shell
cd analyses

python 03_possible_split_patient_adaptive.py \
--reference_db /path/to/reference_db_final_with_optimized.pkl \
--output_csv /path/to/adaptive_split_candidates_genus_P99.csv \
--level genus \
--parent_level family \
--percentile_thresh 99.0 \
--skip_parents_with_lt 2
```

## Citation
If you think SnailDist is useful, please cite our work when you use it:

B. Y., X. F., M. W., X. W.. Deep feature distances enable adaptive thresholds and data-driven taxonomic revision in DNA barcoding. Submitting.

## License
This source code is licensed under the MIT license found in the LICENSE file in the root directory of this source tree.
