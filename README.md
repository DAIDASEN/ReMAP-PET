# ReMAP-PET

**ReMAP-PET: Region-guided Metabolic Alignment with Partial-tuned PET Encoders**

This is the official code repository for our EMNLP 2025 submission.

<p align="center">
  <img src="figures/Method.png" width="95%"/>
</p>

## Overview

ReMAP-PET learns region-grounded FDG-PET metabolic representations by supervising a partially-tuned MedicalNet 3D ResNet-50 with brain regional standardized uptake value ratio (SUVR) profiles through joint regression and contrastive objectives. The framework enables the encoder to learn the metabolic semantics underlying PET modality, rather than treating PET as generic volumetric data.

**Key contributions:**
- A two-stage framework that first aligns PET embeddings with 120-region SUVR profiles (Stage 1), then connects the metabolic embedding to clinical language via contrastive alignment with frozen BioClinicalBERT (Stage 2).
- Demonstrates that partial tuning (unfreezing only `layer4`) is uniquely effective for ResNet's convolutional bottleneck architecture — it does **not** generalize to ViT or U-Net backbones.
- End-to-end PET-to-report generation through SUVR-constrained verbalization.
- Linear probing confirms that learned embeddings retain clinically relevant information without task-specific fine-tuning.

## Architecture

<p align="center">
  <img src="figures/Intro.png" width="60%"/>
</p>

ReMAP-PET is specifically defined as:
```
MedicalNet 3D ResNet-50
+ layer4 partial tuning
+ PET-SUVR regression (λ=1.0)
+ PET-SUVR contrastive alignment (λ=0.2)
```

## Main Results

### Stage 1: PET-SUVR Alignment (153 test subjects)

| Encoder | SUVR MAE ↓ | Pearson ↑ | PET→SUVR R@1 ↑ | SUVR→PET R@1 ↑ |
|---|---|---|---|---|
| MedicalNet (frozen) | 0.117 | 0.739 | 0.026 | 0.046 |
| BrainIAC (frozen) | 0.125 | 0.707 | 0.013 | 0.020 |
| BrainFM (frozen) | 0.097 | 0.838 | 0.373 | 0.458 |
| SAM-Med3D (frozen) | 0.115 | 0.829 | 0.163 | 0.196 |
| SwinUNETR (frozen) | 0.100 | 0.824 | 0.118 | 0.144 |
| **ReMAP-PET** | **0.070** | **0.920** | **0.778** | **0.922** |

### Clinical Probing (Linear Probe AUROC)

| Encoder | 3-way ↑ | AD vs CN ↑ | pMCI vs sMCI ↑ |
|---|---|---|---|
| MedicalNet (frozen) | 0.747 | 0.929 | 0.719 |
| **ReMAP-PET** | **0.752** | **0.946** | **0.787** |
| *SUVR (ceiling)* | *0.774* | *0.943* | *0.835* |

<p align="center">
  <img src="figures/similarity_matrix.png" width="80%"/>
</p>

## Project Structure

```
ReMAP-PET/
├── src/                                   # Core training code
│   ├── pet_vlm_dataset.py                 # Dataset & data loading
│   ├── train_pet_foundation.py            # Stage 1: PET-SUVR alignment training
│   ├── train_pet_foundation_epoch_ckpt.py # Stage 1 with per-epoch checkpointing
│   ├── train_pet_text_alignment.py        # Stage 2: PET-Text alignment training
│   ├── train_pet_vlm_baseline.py          # Baseline VLM training
│   └── generate_region_text.py            # SUVR → region text generation
├── evaluation/                            # Evaluation & statistical analysis
│   ├── evaluate_pet_foundation.py         # Stage 1 evaluation
│   ├── evaluate_pet_text_alignment.py     # Stage 2 evaluation
│   ├── evaluate_pet_clinical_probe.py     # Clinical linear probing
│   ├── evaluate_suvr_clinical_probe.py    # SUVR ceiling evaluation
│   ├── probe_mlp_remap.py                 # MLP probe comparison
│   ├── bootstrap_ci.py                    # Bootstrap confidence intervals
│   ├── bootstrap_all_baselines.py         # Bootstrap CI for all baselines
│   └── bootstrap_clinical_all.py          # Bootstrap CI for clinical probes
├── utils/                                 # Utility scripts
│   ├── export_embeddings.py               # Export learned embeddings
│   ├── extract_embeddings.py              # Extract embeddings for visualization
│   ├── export_case_study.py               # Export case study data
│   ├── match_adni_metadata.py             # ADNI metadata matching
│   ├── generate_pet_reports.py            # End-to-end PET report generation
│   └── verbalize_region_text_with_llm.py  # LLM-based report verbalization
├── scripts/                               # Shell launch scripts
│   ├── launch_retrain.sh                  # ReMAP-PET retraining launcher
│   └── run_clinical_probes*.sh            # Clinical probe batch runners
├── figures/                               # Paper figures (PNG)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies
- Python 3.9+
- PyTorch
- nibabel
- numpy, pandas, scikit-learn
- transformers (for BioClinicalBERT and LLM verbalization)

## Usage

### Stage 1: PET-SUVR Alignment

```bash
python src/train_pet_foundation.py \
    --backbone medicalnet \
    --encoder-train-scope layer4 \
    --train-csv metadata/splits/train.csv \
    --val-csv metadata/splits/val.csv \
    --epochs 100 --batch-size 4 --lr 1e-5 \
    --contrastive-weight 0.2 --regression-weight 1.0 \
    --output-size 96 96 96
```

### Stage 2: PET-Text Alignment

```bash
python src/train_pet_text_alignment.py \
    --checkpoint runs/foundation/stage1_best.pt \
    --train-csv metadata/splits/pet_region_text_train.csv \
    --val-csv metadata/splits/pet_region_text_val.csv \
    --text-model emilyalsentzer/Bio_ClinicalBERT
```

### Evaluation

```bash
# Stage 1 evaluation
python evaluation/evaluate_pet_foundation.py \
    --checkpoint runs/foundation/stage1_best.pt \
    --test-csv metadata/splits/test.csv

# Clinical probing
python evaluation/evaluate_pet_clinical_probe.py \
    --checkpoint runs/foundation/stage1_best.pt \
    --train data/metadata/splits/train_clinical.csv \
    --test data/metadata/splits/test_clinical.csv

# Bootstrap confidence intervals
python evaluation/bootstrap_all_baselines.py
```

## Data

This project uses FDG-PET scans and matched SUVR profiles from the ADNI dataset. Due to data use agreements, the raw imaging data cannot be shared publicly. Researchers can apply for access at [ADNI](https://adni.loni.usc.edu/).

Each subject requires:
- A 3D FDG-PET NIfTI volume
- A 120-region SUVR CSV file (derived from the AAL atlas)

## Citation

```bibtex
@inproceedings{zhang2025remappet,
  title={ReMAP-PET: Region-guided Metabolic Alignment with Partial-tuned PET Encoders},
  author={Zhang, Dai},
  booktitle={Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year={2025}
}
```

## License

This project is released for academic research purposes.
