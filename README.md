# FedMO-Net: Federated Multi-Omics Pan-Cancer Representation Learning

Code repository for **FedMO-Net**, a federated multi-omics autoencoder framework across five omics modalities (`CNV`, `Methylation`, `miRNA`, `mRNA`, `Mutation`) supporting missing-modality masking, cross-modal reconstruction, and downstream pan-cancer evaluation.

## Repository Structure

```text
pancancer/
├── code/
│   ├── config.yaml                 
│   ├── Networks.py                 # ModalEncoder, TransformerFusion, ConditionalNN, ModalDecoder, AutoEncoder
│   ├── dataset.py                  # TCGAMultiModalDataset and collate_fn
│   ├── FederatedMinMaxScaler.py    
│   ├── loss.py                     # Reconstruction
│   ├── utils.py                    # Path helpers, device resolution, and modality dropout masking
│   ├── pre_training.py             # Centralized / single-client autoencoder pretraining
│   ├── FedTrain.py                 # Multi-process federated pretraining (FedAvg)
│   ├── cancer_classify/            # Pan-cancer subtype probing, CPTAC zero/few-shot, t-SNE
│   ├── msi_prediction_task/        # MSI classification, GradientSHAP, exact modality Shapley
│   ├── PAM50/                      # METABRIC PAM50 fine-tuning and mRNA GradientSHAP
│   └── survival_analysis/          # Per-cancer 5-fold survival CV, KM curves, and GradientSHAP
├── datasets/                       # Input datasets directory
└── results/                        # Saved checkpoints, predictions, tables, and figures
```

## Setup

```bash
pip install -r requirements.txt
```

All scripts resolve `datasets/` and `results/` relative to the repository root (`utils.PROJECT_ROOT`), so commands can be run from either the repository root or subdirectories.

## Expected Data Layout (`datasets/`)

```text
datasets/
├── pancanAtlas/
│   ├── CNV.csv, Methylation.tsv, miRNA.csv, mRNA.csv, mutations.maf, clinical.xlsx
│   └── cleaned/
│       ├── aligned/
│       │   ├── {CNV,Methylation,miRNA,mRNA,Mutation}_aligned.csv
│       │   ├── mask.csv
│       │   ├── clinical_aligned.csv
│       │   ├── train/client_{0..9}/
│       │   ├── validation/
│       │   └── test/
│       ├── msi/                    # tcga_MSI.csv and aligned MSI subset
│       ├── cptac/merged/           # CPTAC cohort aligned to TCGA feature space
│       └── brca_subtype/metabric_brca_3m/{train,validation,test}/
├── CPTAC/                          # Raw CPTAC files and convert_id.txt
└── brca_metabric/                  # Raw METABRIC cohort files
```

## Outputs (`results/`)

Model checkpoints, statistics, tables, and figures are saved under `results/`:

- `results/fedavg/` — federated client (`client_0`..`client_9`) and `global/best_autoencoder.pt` checkpoints
- `results/pretrain/` — centralized / single-client / scratch pretrained checkpoints and downstream task outputs
- `results/survival_analysis/` — aggregated survival CV matrices and summary tables

## Usage

### 1. Federated / Centralized Pretraining

```bash
# Federated pretraining (FedAvg)
python code/FedTrain.py

# Single-client / centralized pretraining
python code/pre_training.py
```

### 2. Downstream Tasks & Interpretability

```bash
# Pan-cancer type classification & CPTAC external evaluation
python code/cancer_classify/SubtypeTask.py
python code/cancer_classify/cptac_cancer_type_zeroshot.py

# MSI prediction & attribution
python code/msi_prediction_task/msi_train.py
python code/msi_prediction_task/msi_gradientshap.py

# PAM50 subtype fine-tuning & attribution (METABRIC)
python code/PAM50/metabractest.py
python code/PAM50/pam50_gradientshap.py

# Per-cancer survival CV, KM curves & attribution
python code/survival_analysis/tcga_survival_percancer_cv.py
python code/survival_analysis/analyze_survival_cv.py
python code/survival_analysis/make_survival_table.py
python code/survival_analysis/survival_gradientshap.py
```
