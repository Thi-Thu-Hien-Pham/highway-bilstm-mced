# Highway-BiLSTM for Multi-Cancer Early Detection and Tissue-of-Origin Classification

Official training, validation, hyperparameter optimization, and testing source code for:

> **Highway-BiLSTM Attention Networks for Pan-Cancer Detection and Localization from Serum miRNomes**  
> Thanh-Hai Le, Quoc-Thinh Dinh, Cheng-Yang Liu, Quoc-Hung Phan, Chan-Khon Huynh, and Thi-Thu-Hien Pham

> **Repository Scope:** This repository contains **only** the reproducible source code, configurations, biomarker lists, and supplementary tables for data preparation, model training, validation, hyperparameter optimization, and testing. Scripts for generating manuscript documents and publication figures are intentionally excluded.

---

## Architecture Overview

The pipeline strictly separates **single-sample (`N = 1`) intra-sample calibration** (`src/highway_bilstm/data/normalization.py`) from the **dual-stream `HighwayBiLSTM` neural network** (`src/highway_bilstm/models/highway_bilstm.py`), eliminating cohort-level ComBat or pooled Z-score dependencies at inference time:

```mermaid
flowchart TD
    A["Raw Serum miRNome (2,550 miRNAs, GPL21263)"] --> B["N = 1 Invariant Internal Control Calibration<br/>src/highway_bilstm/data/normalization.py<br/>log2(max(x, 0.1)) - mean(controls) + 10.9"]
    B --> C["Leakage-Free Training-Split Selection<br/>Top 150 ANOVA miRNAs + StandardScaler (seed=42)"]
    C --> D1["Stream A: Pseudo-Sequential Tokens (30 x 5)<br/>Linear(5->64) + LN + GELU -> 2-Layer BiLSTM -> 8-Head Attention (512-d)"]
    C --> D2["Stream B: Continuous Tabular Highway<br/>150-d -> 2x [Linear(256) + BN + GELU + Dropout] (256-d)"]
    D1 --> E["Fusion Head: Concat(512 + 256 = 768-d) -> Linear(256) + LN + GELU"]
    D2 --> E
    E --> F1["Task 1: Binary Screening (N_test = 3,238)<br/>98.24% Acc | 0.9970 ROC-AUC"]
    E --> F2["Task 2: 13-Class TOO (N_test = 1,985)<br/>92.34% Acc | 0.9966 Macro AUC"]
```

Complementarily, the scale-invariant **24-Rule BiLSTM** (`src/highway_bilstm/models/rule_bilstm.py`) encodes 24 pairwise expression inequalities (`configs/rule_24_pairs.csv`) for zero-shot external screening at a fixed prespecified threshold (`>= 9/24 = 0.3750`).

---

## Repository Structure

```text
highway-bilstm-mced/
├── configs/
│   ├── anova_top150_mirnas.csv          # Full list of 150 ANOVA-selected miRNAs & 30 tokens (Table S1)
│   ├── rule_24_pairs.csv                # Complete 24 pairwise miRNA diagnostic rules (Table S2)
│   ├── best_hyperparameters.json        # Optimal Optuna TPE configuration (Table 2)
│   ├── target_genes_32.json             # 32 Figure 9A target genes & 12 curated Reactome v99 IDs (Table 6)
│   ├── gpl21263_mimat_to_mirna.json     # GPL21263 MIMAT probe -> mature hsa-miR-* mapping (2,550 probes)
│   └── rules_24.json                    # Machine-readable rules & 3 invariant internal controls
├── src/highway_bilstm/
│   ├── constants.py                     # Seed (42), 13 cancer classes, rules, GEO cohort URLs
│   ├── data/
│   │   ├── normalization.py             # Single-sample (N = 1) Toray invariant internal control calibration
│   │   ├── preprocessing.py             # 24-rule sequence encoding, ANOVA F-test selection, 30x5 tokenization
│   │   ├── gse211692.py                 # GSE211692 GEO download, raw extraction, TNM clinical stage parser
│   │   ├── splits.py                    # Leakage-free 80/20 splits for Task 1 (12,952/3,238) & Task 2 (7,936/1,985)
│   │   └── external.py                  # 4 external GPL21263 GEO downloaders, parsers, healthy/benign subgroups
│   ├── models/
│   │   ├── highway_bilstm.py            # Dual-stream HighwayBiLSTM + Multi-Head / Additive Attention
│   │   ├── tabular_mlp.py               # Stream-B-only dense tabular MLP baseline (StreamBHighwayMLP)
│   │   ├── rule_bilstm.py               # 24-rule RuleChainingBiLSTM
│   │   └── baselines.py                 # 4-rule miRBiT & 24-rule prespecified score classifier (>= 9/24)
│   └── evaluation/
│       └── metrics.py                   # Binary, 13-class OvR Table 4, TNM stage, control-subgroup, PPV/NPV
├── scripts/
│   ├── prepare_data.py                  # Download all 5 GEO datasets & extract cached matrices/clinical stages
│   ├── train_task1_rule_bilstm.py       # Task 1: 24-rule BiLSTM + 4-rule miRBiT + naive TOO ablation
│   ├── train_task1_highway_bilstm.py    # Task 1: 150-feature dual-stream HighwayBiLSTM binary classifier
│   ├── train_task2_too_baseline.py      # Task 2: Baseline 13-class HighwayBiLSTM (reproduces Table 4)
│   ├── optimize_task2_optuna.py         # Task 2: 20-trial Optuna TPE search & weighted retraining
│   ├── benchmark_tabular_baselines.py   # Table 3: XGBoost, LightGBM, CatBoost, TabNet, Tabular MLP, 5-fold CV & matched control
│   ├── run_reactome_enrichment.py       # Table 6: Reactome v99 pathway over-representation analysis (32 target genes)
│   ├── evaluate_external_binary.py      # External zero-shot binary validation (reproduces Table 5)
│   └── evaluate_external_too.py         # External zero-shot 13-class TOO validation (N = 3,543 cancers)
├── supplementary/
│   ├── Supplementary_Material.docx      # Tables S1 (150 miRNAs), S2 (24 rules), S3 (TNM stages & benign controls)
│   └── Supplementary_Material.pdf       # Rendered PDF copy of Supplementary Materials
├── tests/                               # Pytest unit tests
├── requirements.txt
└── pyproject.toml
```

---

## Installation

Python `>= 3.10` and PyTorch `>= 2.1` (CUDA GPU recommended for training and Optuna search) are required.

```bash
git clone https://github.com/Thi-Thu-Hien-Pham/highway-bilstm-mced.git
cd highway-bilstm-mced
pip install -r requirements.txt
pip install -e .
```

*(If running without `pip install -e .`, prefix commands with `PYTHONPATH=src` on Linux/macOS or `$env:PYTHONPATH="src"` in PowerShell.)*

---

## Downloading the 5 NCBI GEO Cohorts (`GPL21263`) & Preparing Data

All five cohorts are publicly hosted on NCBI GEO under platform **GPL21263** (Toray 3D-Gene Human miRNA Oligo Chip):
1. `GSE211692` — Discovery cohort (`N = 16,190`: `9,921` across 13 solid cancers, `5,643` healthy volunteers, `626` benign controls)
2. `GSE106817` — External ovarian & multi-cancer cohort (`N = 4,046`)
3. `GSE112264` — External prostate & multi-cancer male cohort (`N = 1,591`)
4. `GSE113486` — External bladder & multi-cancer cohort (`N = 972`)
5. `GSE139031` — External glioma/CNS & benign control cohort (`N = 580`)

### Step 1: Download all 5 GEO datasets

```bash
# Downloads GSE211692_series_matrix.txt.gz, GSE211692_RAW.tar, and the 4 external series matrices
python scripts/prepare_data.py --download-all-geo --include-raw-tar --cache-dir data_cache
```

Extract `GSE211692_RAW.tar` into `data/GSE211692_RAW/`, place the cohort metadata files (`mapping_file.txt`, `meta_train_full.csv`, `metadata_full_benign_marked.csv`, and external `*_metadatah.csv`) under `data/`, and build the cached matrices:

### Step 2: Extract discovery matrices & TNM clinical stage metadata

```bash
python scripts/prepare_data.py \
  --raw-dir data/GSE211692_RAW \
  --mapping-file data/mapping_file.txt \
  --meta-train data/meta_train_full.csv \
  --meta-benign data/metadata_full_benign_marked.csv \
  --series-matrix data_cache/GSE211692_series_matrix.txt.gz \
  --cache-dir data_cache \
  --extract-full --extract-32 --parse-clinical
```

---

## Reproducing Manuscript Results (Tables 1–6)

Running `scripts/optimize_task2_optuna.py` also writes `outputs/task2_optuna/anova_tokenization_mapping.csv` from the Task 2 tuning split (`N = 6,745`, matching `configs/anova_top150_mirnas.csv`, Table 1, and Supplementary Table S1) along with `best_hyperparameters.json` (Table 2).

### Reproduce Table 3 — Comparative Benchmark (Task 1 & Task 2 on `GSE211692`)

```bash
# 1. Task 1 (24-Rule BiLSTM, 4-Rule miRBiT rerun, and Naive Rule-Chaining TOO Ablation; N_test = 3,238)
python scripts/train_task1_rule_bilstm.py \
  --parquet data_cache/mirna_32_dataset.parquet \
  --clinical-csv data_cache/GSE211692_clinical_metadata.csv \
  --output-dir outputs/task1_rule_bilstm

# 2. Task 1 (150-Feature Dual-Stream Highway-BiLSTM Binary Screening; N_test = 3,238)
python scripts/train_task1_highway_bilstm.py \
  --npz data_cache/full_mirnome_matrix.npz \
  --config configs/best_hyperparameters.json \
  --clinical-csv data_cache/GSE211692_clinical_metadata.csv \
  --output-dir outputs/task1_highway_bilstm

# 3. Task 2 (Baseline 13-Class Highway-BiLSTM; N_test = 1,985)
python scripts/train_task2_too_baseline.py \
  --npz data_cache/full_mirnome_matrix.npz \
  --clinical-csv data_cache/GSE211692_clinical_metadata.csv \
  --output-dir outputs/task2_too_baseline

# 4. Task 2 (Optuna TPE 20-Trial Optimization + Weighted Retraining; N_test = 1,985)
python scripts/optimize_task2_optuna.py \
  --npz data_cache/full_mirnome_matrix.npz \
  --clinical-csv data_cache/GSE211692_clinical_metadata.csv \
  --output-dir outputs/task2_optuna
# Or retrain directly from the optimal Table 2 hyperparameters:
python scripts/optimize_task2_optuna.py --skip-search --config configs/best_hyperparameters.json --npz data_cache/full_mirnome_matrix.npz --output-dir outputs/task2_optuna
# 5. Table 3 — Direct tabular baselines, strict in-fold 5-fold CV & matched Highway-BiLSTM control
#    (Downloads & parses GSE211692_processed_data_matrix.txt.gz automatically if NPZ is missing)
python scripts/benchmark_tabular_baselines.py \
  --cache-dir data_cache \
  --npz data_cache/gse211692_processed.npz \
  --output-dir outputs/tabular_baselines
```

### Reproduce Table 6 — Reactome Pathway Over-Representation Analysis (32 Target Genes)

```bash
# Queries Reactome Pathway Knowledgebase (https://reactome.org/license | https://reactome.org/cite)
python scripts/run_reactome_enrichment.py \
  --genes-json configs/target_genes_32.json \
  --output-dir outputs/reactome
```

### Reproduce Table 4 — Per-Class 13-Cancer TOO Performance (`N_test = 1,985`)

Running `scripts/train_task2_too_baseline.py` above writes the complete Table 4 per-class sensitivity, one-vs-rest specificity, precision, and F1-score table, confusion matrix, stage-stratified breakdown, and 150-feature ANOVA token mapping to:
- `outputs/task2_too_baseline/per_class_metrics.csv`
- `outputs/task2_too_baseline/confusion_matrix.csv`
- `outputs/task2_too_baseline/metrics.json`
- `outputs/task2_too_baseline/anova_tokenization_mapping.csv`

### Reproduce Table 5 — Zero-Shot External-Cohort Validation (`N = 7,189` across 4 GEO Cohorts)

```bash
# Binary screening at prespecified threshold >= 9/24 rules (0.3750) -> outputs/external_binary/external_binary_summary.csv
python scripts/evaluate_external_binary.py \
  --external-dir data_cache/external_cohorts \
  --meta-dir data/external_meta \
  --mimat-map configs/gpl21263_mimat_to_mirna.json \
  --output-dir outputs/external_binary

# Zero-shot 13-class TOO evaluation across 3,543 external cancer specimens -> outputs/external_too/external_cohorts_too_evaluation.csv
python scripts/evaluate_external_too.py \
  --checkpoint outputs/task2_optuna/best_optimized_model.pt \
  --config configs/best_hyperparameters.json \
  --discovery-npz data_cache/full_mirnome_matrix.npz \
  --external-dir data_cache/external_cohorts \
  --meta-dir data/external_meta \
  --mimat-map configs/gpl21263_mimat_to_mirna.json \
  --output-dir outputs/external_too
```

---

## Summary of Benchmark Results

| Model | Task / Cohort (`N_test`) | Accuracy | Sensitivity | Specificity (Healthy / Benign) | Weighted / Macro F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **150-Feature Highway-BiLSTM** | Task 1 (`3,238`) | **98.24%** | **99.75%** | **95.81%** (`99.65%` / `56.76%`) | — | **0.9970** |
| **24-Rule BiLSTM** | Task 1 (`3,238`) | 96.70% | 98.15% (`99.10%` Stage 0–II) | 94.35% (`99.65%` / `40.54%`) | 0.9734 | 0.9951 |
| **4-Rule miRBiT (Rerun)** | Task 1 (`3,238`) | 96.20% | 99.50% | 90.89% | — | — |
| **XGBoost** *(GEO processed matrix)* | Task 1 (`3,238`) / Task 2 (`1,985`) | 98.33% / 81.46% | 99.70% | 96.17% (`99.82%` / `63.49%`) | 0.8084 / 0.7833 | 0.9978 / 0.9831 |
| **LightGBM** *(GEO processed matrix)* | Task 1 (`3,238`) / Task 2 (`1,985`) | 98.33% / 81.76% | 99.80% | 96.01% (`99.82%` / `61.90%`) | 0.8111 / 0.7831 | 0.9978 / 0.9809 |
| **CatBoost** *(GEO processed matrix)* | Task 1 (`3,238`) / Task 2 (`1,985`) | 98.36% / 80.05% | 99.75% | 96.17% (`99.82%` / `63.49%`) | 0.7925 / 0.7634 | 0.9979 / 0.9829 |
| **TabNet** *(GEO processed matrix)* | Task 1 (`3,238`) / Task 2 (`1,985`) | 97.78% / 84.18% | 98.99% | 95.85% (`99.82%` / `60.32%`) | 0.8413 / 0.8211 | 0.9953 / 0.9850 |
| **Tabular MLP (Stream-B-Only)** *(processed)* | Task 1 (`3,238`) / Task 2 (`1,985`) | 97.99% / 87.86% | 99.24% | 96.01% (`99.91%` / `61.11%`) | 0.8773 / 0.8634 | 0.9960 / 0.9901 |
| **Highway-BiLSTM (Matched Ctrl)** *(processed)* | Task 2 (`1,985`, `d_h=128`, 35 ep) | **88.46%** | **89.73%** (Stage 0–II Acc) | — | **0.8831 / 0.8734** | **0.9900** |
| **Naive Rule-Chaining BiLSTM** | Task 2 (`1,985`) | 45.65% | — | — | 0.4300 / 0.3910 | — |
| **Baseline Highway-BiLSTM** *(`RAW.tar`)* | Task 2 (`1,985`) | 92.29% | 92.90% (Stage 0–II Acc) | >98.1% OvR across 13 classes | 0.9224 / 0.9097 | 0.9858 |
| **Optuna Highway-BiLSTM** *(`RAW.tar`)* | Task 2 (`1,985`) | **92.34%** | **92.82%** (Stage 0–II Acc) | — | **0.9241 / 0.9119** | **0.9966** |

> **Task 2 Strict In-Fold 5-Fold Stratified CV (`N = 7,936`, GEO processed matrix):** XGBoost `79.79% ± 0.55%`, LightGBM `80.04% ± 0.86%`, Tabular MLP (Stream-B-only) `87.53% ± 0.42%`.  
> **Table 6 Reactome v99 ORA (`32` target genes, `0` unmapped, `449` enriched pathways at BH-FDR `< 0.05`):** Key enriched axes include **RTK / Growth Factor & PI3K–AKT–mTOR** (`R-HSA-5663202`, FDR `1.04×10⁻¹⁴`; `R-HSA-2219528`, FDR `5.16×10⁻¹⁰`; `R-HSA-9006934`, FDR `1.45×10⁻⁸`), **Immune / Benign-Inflammation Boundary** (`R-HSA-6785807` IL-4/IL-13, `R-HSA-449147` Interleukins, `R-HSA-1280215` Cytokines; all FDR `1.04×10⁻¹⁴`), **TP53 / Apoptosis** (`R-HSA-109581`, FDR `7.54×10⁻⁸`; `R-HSA-3700989`, FDR `1.89×10⁻⁷`), and **Lineage Transcription** (`R-HSA-8878159` RUNX3, FDR `1.04×10⁻¹⁴`; `R-HSA-8864260` TFAP2/AP-2, FDR `8.50×10⁻¹¹`). Reactome terms: https://reactome.org/license and https://reactome.org/cite.

| External GEO Cohort (`GPL21263`) | Composition | `N` | ROC-AUC | Acc (`>=9/24`) | Sens | Combined Spec | Healthy Spec | Benign Spec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GSE106817` | Ovarian & Multi-Cancer | 4,046 | 0.8868 | 80.5% | 87.8% | 77.5% | 84.8% | 16.4% |
| `GSE112264` | Prostate & Multi-Cancer Male | 1,591 | 0.7859 | 81.3% | 86.3% | 58.2% | 90.2% | 52.7% |
| `GSE113486` | Bladder & Multi-Cancer | 972 | 0.9173 | 85.3% | 85.0% | 88.0% | 88.0% | N/A |
| `GSE139031` | Glioma/CNS & Benign Controls | 580 | 0.5569 | 52.9% | 49.8% | 55.4% | 84.1% | 28.3% |

---

## Supplementary Material & Tests

- Complete supplementary tables (**Table S1**: 150 ANOVA miRNAs across 30 tokens; **Table S2**: 24 pairwise diagnostic rules; **Table S3**: TNM stage and benign-control stratification) are provided in [`supplementary/Supplementary_Material.docx`](supplementary/Supplementary_Material.docx), alongside machine-readable CSVs in [`configs/anova_top150_mirnas.csv`](configs/anova_top150_mirnas.csv) and [`configs/rule_24_pairs.csv`](configs/rule_24_pairs.csv).
- Run the unit test suite via:

```bash
pytest -v
```

---

## Citation

```bibtex
@article{le2026highwaybilstm,
  title={Multi-Cancer Early Detection and Tissue-of-Origin Classification via Highway-BiLSTM Networks with Multi-Head Attention on Circulating Serum miRNomes},
  author={Le, Thanh-Hai and Dinh, Quoc-Thinh and Liu, Cheng-Yang and Phan, Quoc-Hung and Huynh, Chan-Khon and Pham, Thi-Thu-Hien},
  year={2026}
}
```
