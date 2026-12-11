# EpiSeq-5hmC

**Discriminating 5-hydroxymethylcytosine-enriched from 5-methylcytosine-dominant CpG sites by integrating DNA sequence and chromatin features**

EpiSeq-5hmC is a dual-stream convolutional neural network that integrates DNA sequence context and tissue-matched chromatin features to distinguish 5hmC-enriched from 5mC-dominant CpG sites in seven adult mouse tissues. The released model achieved an AUROC of 0.9494 and 89.06% accuracy on the representative validation split (chr2, chr14, chr17, and chr18).

## Highlights

- **Multimodal architecture**: Dual-stream CNN combining 1 kb DNA sequence (one-hot encoded) with five chromatin marks (CTCF, DNase-seq, H3K4me1, H3K4me3, POLR2A) from a ±10 kb window
- **Ternary atlas ground truth**: High-confidence labels derived from base-resolution ternary methylome atlas (unmethylated C, 5mC, 5hmC)
- **Ablation on the representative validation split** yielded 85.94% accuracy with chromatin alone and 67.12% with sequence alone.
- **Leave-one-tissue-out (LOTO) evaluation** yielded AUROCs ranging from 0.709 in thymus to 0.943 in lung.

## Repository Structure

```
EpiSeq-5hmC/
├── README.md                  # Project documentation
├── LICENSE                    # MIT License
├── environment.yml            # Conda environment specification
├── config.yaml                # Model training configuration
│
├── src/
│   ├── model.py               # EpiSeq5hmCModel (full / seq-only / epi-only)
│   ├── dataset.py             # Dataset class and data utilities
│   ├── train.py               # Cross-chromosomal training
│   ├── train_ablation.py      # Ablation study (seq / epi / full)
│   ├── train_loto.py          # Leave-one-tissue-out training
│   └── calibrate.py           # Tissue-specific threshold calibration
│
├── splits/
│   ├── chrom_splits.txt       # 100 chromosome partitions (pre-generated)
│   └── generate_splits.py     # Script to regenerate splits
│
├── models/
│   └── best_model_cv.pth      # Full model for the representative validation split
│
└── data/
    ├── README.md              # Data download and preparation guide
    ├── prepare_targets.py     # Generate ternary target labels
    ├── ternary_targets_sample.csv              # Sample output for verification
    └── output_unique_matched.tsv               # ENCODE sample metadata
```

## System Requirements

- **Python**: 3.10 or higher
- **GPU**: NVIDIA GPU with CUDA support (recommended; CPU training is possible but slow)
- **RAM**: 16 GB minimum (32 GB recommended for loading GEO matrices)
- **Disk**: 
  - ENCODE BigWig files: ~15 GB
  - GEO matrices: ~2 GB
  - mm10 reference genome: ~830 MB compressed (~2.6 GB uncompressed)

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/GenoAI-lab/EpiSeq-5hmC.git
cd EpiSeq-5hmC
```

### 2. Create and activate conda environment
```bash
conda env create -f environment.yml
conda activate EpiSeq-5hmC
```

### 3. Install PyTorch
> **Note:** The `environment.yml` does not include a CUDA-specific PyTorch build,
> as the appropriate version depends on your hardware and driver setup.
> Follow the instructions below based on your environment.

#### GPU (recommended) — install matching your CUDA version
```bash
# CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4
pip install torch --index-url https://download.pytorch.org/whl/cu124

# CUDA 13.0
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

Not sure which CUDA version you have? Run `nvidia-smi` to check.

#### CPU only

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

> For the full list of available PyTorch builds, visit:
> https://pytorch.org/get-started/locally/


### 4. Verify installation
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```


## Quick Start

### 1. Prepare data

Download external datasets following the instructions in [`data/README.md`](data/README.md), then generate target labels:

```bash
cd data
python prepare_targets.py
cd ..
```

### 2. Train the model

```bash
# Train the full model on the representative chromosome split
python src/train.py --split_idx 0 --config config.yaml

# Ablation study
python src/train_ablation.py --mode seq  --split_idx 0 --config config.yaml
python src/train_ablation.py --mode epi  --split_idx 0 --config config.yaml
python src/train_ablation.py --mode full --split_idx 0 --config config.yaml

# Leave-one-tissue-out
python src/train_loto.py --exclude_tissue Liver --split_idx 0 --config config.yaml
```

### 3. Estimate a retrospective tissue-specific threshold

`calibrate.py` selects the threshold that maximizes Youden's J on the labeled sites of the held-out tissue and evaluates accuracy on those same sites. This corresponds to the retrospective reference (`T_oracle`) in Supplementary Table S7B.

```bash
python src/calibrate.py --tissue Liver --model_path results/model_loto_no_Liver_cv0.pth --config config.yaml
```

## Data Sources

| Source | Description | Access |
|--------|-------------|--------|
| Ternary methylome atlas | Base-resolution 5mC/5hmC measurements (bACE-Infinium) | [GEO GSE290585](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290585) |
| Sample metadata | ZD → BS/bACE array mapping, tissue, age | [Zenodo 17109847](https://zenodo.org/records/17109847) |
| Chromatin features | 35 BigWig signal tracks (5 marks × 7 tissues) | [ENCODE](https://www.encodeproject.org) |
| Probe manifest | MM285 array annotation (mm10, GENCODEvM25) | [InfiniumAnnotation](https://zwdzwd.github.io/InfiniumAnnotation) |
| Reference genome | mm10 (GRCm38) | [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/) |

See [`data/README.md`](data/README.md) for detailed download instructions and file descriptions.

## Model Architecture

```
Sequence branch:   4 × 1000 (one-hot) → Conv1D blocks → 256-dim feature vector
Chromatin branch:  5 × 40   (binned)  → Conv1D blocks → 128-dim feature vector
Fusion:            384-dim concat → Dense(128) → Dropout(0.5) → Sigmoid → 5hmC-enriched class score
```

Total trainable parameters: ~4.3M

## Model evaluation

### Load the released full model

Run this Python example from the repository root to load the representative validation model on CPU.

```python
import torch
from src.model import EpiSeq5hmCModel

model = EpiSeq5hmCModel(mode="full")
weights = torch.load("models/best_model_cv.pth", map_location="cpu", weights_only=True)
model.load_state_dict(weights)
model.eval()
```

### Leave-one-tissue-out models

Train a separate model for each held-out tissue.

```bash
for tissue in Cerebellum Heart Kidney Liver Lung Spleen Thymus; do
    python src/train_loto.py --exclude_tissue $tissue --split_idx 0 --config config.yaml
done
```

Then estimate the retrospective threshold for each held-out tissue.

```bash
for tissue in Cerebellum Heart Kidney Liver Lung Spleen Thymus; do
    python src/calibrate.py --tissue $tissue \
        --model_path results/model_loto_no_${tissue}_cv0.pth \
        --config config.yaml
done
```

## Key Results

For the independent chromosome test, a separate full model of the same architecture was trained with chr5, chr9, chr12, and chr15 held out from training and model selection (Supplementary Table S4). Across 100 chromosome partitions, the mean full-model AUROC was 0.9369 (SD 0.0159, Supplementary Table S1B).

| Evaluation | Model | AUROC | Accuracy |
|------------|-------|-------|----------|
| Representative validation | Full (released weights) | 0.9494 | 89.06% |
| Representative validation | Sequence only | 0.7342 | 67.12% |
| Representative validation | Chromatin only | 0.9212 | 85.94% |
| Independent chromosome test | Full (separately trained) | 0.9453 | 88.21% |

| LOTO tissue | AUROC | Accuracy (threshold 0.50) | Accuracy (retrospective tissue threshold) |
|-------------|-------|--------------------|-----------------------|
| Lung | 0.943 | 87.23% | 87.19% |
| Heart | 0.933 | 83.52% | 84.94% |
| Kidney | 0.884 | 79.39% | 80.73% |
| Cerebellum | 0.866 | 66.01% | 76.02% |
| Liver | 0.827 | 45.67% | 76.56% |
| Spleen | 0.794 | 43.27% | 75.66% |
| Thymus | 0.709 | 37.62% | 70.09% |

## Citation

If you use EpiSeq-5hmC in your research, please cite:

Bang H. EpiSeq-5hmC: Discriminating 5-hydroxymethylcytosine-enriched from 5-methylcytosine-dominant CpG sites by integrating DNA sequence and chromatin features (2026).

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Contact

- Hyoeun Bang — hebang@suwon.ac.kr
