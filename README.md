# FSRNet

**Frequency-Specific Variable Relationship Modeling for Multivariate Time Series Anomaly Detection**

Fang Zhou, Shihuan Zhang, Guangxiao Song, Jinghan Chen, Zongxiang Wang, Xiaofeng Wang

[Paper](./FSRNet.pdf) · [Model](./ts_benchmark/baselines/catch/models/FSRNet_model.py) · [Training](./ts_benchmark/baselines/catch/FSRNet.py) · [Experiment Scripts](./scripts/multivariate_detection/detect_label)

FSRNet is a framework for modeling frequency-specific variable relationships in multivariate time series anomaly detection. It partitions the spectrum into low-, mid-, and high-frequency subbands according to the spectral energy distribution of the training data. A dedicated variable association graph is learned within each subband, followed by graph-guided feature encoding and dual-domain reconstruction to characterize normal system behavior. This repository provides the PyTorch implementation of FSRNet and experiment scripts for SMD, PSM, MSL, and GECCO.

## Key Contributions

1. **Frequency-specific variable relationship modeling.** FSRNet constructs separate variable association graphs for individual frequency subbands, capturing dependencies that vary across frequency ranges and learning structured, subband-specific representations.
2. **Energy-aware adaptive frequency partitioning.** Subband boundaries are estimated from the spectral energy distribution of the training data, producing three contiguous frequency subbands. The boundaries are determined before model optimization and remain fixed throughout training and inference.
3. **Graph-guided variable feature encoding.** Learned subband associations guide GCN neighborhood aggregation and Transformer-based variable interactions. Graph-enhanced residual connections combine spectral features with structural information.
4. **Dual-domain reconstruction and experimental validation.** Separate decoders reconstruct the complex spectrum of each subband. The reconstructed spectra are concatenated and transformed back to the time domain through irFFT. Training jointly minimizes time- and frequency-domain reconstruction objectives. The paper evaluates the framework through comparisons, ablation studies, and parameter analyses on four real-world datasets.

## Model Overview

<p align="center">
  <img src="./FSRNet.png" alt="Overall architecture of FSRNet" width="100%">
</p>

The framework consists of three main stages:

| Stage | Module | Main Operations |
| --- | --- | --- |
| Spectral partitioning | Energy-Aware Spectral Partition | Normalize input windows, apply rFFT, and partition the spectrum into three subbands using the training spectral energy distribution. |
| Variable feature modeling | Graph Guided Variable Feature Modeling | Encode real, imaginary, and magnitude features; learn subband association graphs; and perform GCN aggregation and graph-guided Transformer encoding. |
| Reconstruction | Dual-Domain Reconstruction | Reconstruct subband spectra with separate real and imaginary linear heads, concatenate the spectra, apply irFFT, and reverse the normalization. |

## Installation

The experiments reported in the paper use PyTorch 2.1.0 on a workstation with an AMD CPU, 384 GB of RAM, and four NVIDIA RTX 3090 GPUs. The following commands illustrate environment setup with Python 3.10 and CUDA 11.8:

```bash
conda create -n fsrnet python=3.10 -y
conda activate fsrnet

python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy<2" -r requirements.txt
```

For other CUDA configurations, refer to the [official PyTorch installation instructions for previous versions](https://pytorch.org/get-started/previous-versions/#v210). Record the Python, PyTorch, CUDA, and GPU versions used for reproduction and keep them consistent across comparison runs.

The main dependencies include PyTorch, NumPy, pandas, scikit-learn, SciPy, einops, and Matplotlib. See [requirements.txt](./requirements.txt) for the full list. TFCAD has additional PyTorch and PyTorch Geometric version requirements; use a separate environment and install its dependencies from [requirements-tfcad.txt](./requirements-tfcad.txt).

## Data Preparation

The paper evaluates FSRNet on four public multivariate datasets:

| Dataset | Variables | Application |
| --- | ---: | --- |
| SMD | 38 | Server machine monitoring |
| PSM | 25 | Server application and system monitoring |
| MSL | 55 | Spacecraft telemetry monitoring |
| GECCO | 9 | Drinking-water quality and operational monitoring |

The data loader follows the TAB/CATCH preprocessing format. Refer to the [CATCH data preparation instructions](https://github.com/decisionintelligence/CATCH#data-preparation) for preprocessed datasets. Extract and organize the files as follows:

```text
dataset/
└── anomaly_detect/
    ├── DETECT_META.csv
    └── data/
        ├── SMD.csv
        ├── PSM.csv
        ├── MSL.csv
        └── GECCO.csv
```

Keep the data files together with their accompanying `DETECT_META.csv`. In the metadata, `file_name` must match the corresponding CSV filename, and `train_lens` specifies the length of the original training segment. The loader uses this information to separate training and test data. The original training segment is then split chronologically into an 80% fitting subset and a 20% validation subset.

## Random Seeds and Repeated Runs

The main experiments use five random seeds. Each model is trained independently five times on each dataset:

```text
2019, 2020, 2021, 2022, 2023
```

The experiment scripts use the following loop:

```bash
for seed in 2019 2020 2021 2022 2023; do
  # Start an independent run with --seed "$seed".
  ...
done
```

The evaluation entry point sets the Python, NumPy, and PyTorch random seeds before each training run. Pair FSRNet and baseline results by dataset and random seed when conducting paired comparisons. Report the mean and sample standard deviation across the five runs, using `ddof=1` for the standard deviation.

For an initial single-seed run, temporarily replace the seed list in the corresponding script with `2019`. Use all five seeds for the complete reproduction.

## FSRNet Training Configuration

The following training settings are shared across the four datasets:

| Parameter | Configuration Key | Value |
| --- | --- | --- |
| Input window length | `seq_len` | 192 |
| Training window stride | Data loader setting | 1 |
| Fitting/validation split | Data partition setting | 8:2, chronological |
| Optimizer | Optimizer setting | Adam |
| Learning rate | `lr` | 0.0005, constant during training |
| Batch size | `batch_size` | 128 |
| Number of frequency subbands | Model architecture | 3 |
| Target energy quantiles | `band_energy_quantiles` | `[0.6, 0.9]` |
| Frequency partition mode | `band_mode` | `sensor` |
| Retained neighbors per variable | `graph_topk` | 6 |
| Graph enhancement coefficient | `graph_alpha` | 0.5 |
| Graph learning temperature | `graph_temperature` | 0.7 |
| Frequency-domain reconstruction loss weight | `auxi_lambda` | 0.05 |
| Transformer layers | `e_layers` | 2 |
| Attention heads | `n_heads` | 4 |
| Validation early-stopping patience | `patience` | 3 |

Dataset-specific settings in the current main experiment scripts are listed below:

| Dataset | Maximum Epochs `num_epochs` | Graph Feature Dimension `graph_dim` | GCN Layers `graph_layers` | Feed-Forward Dimension `d_ff` | `dropout` | Script GPU ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMD | 1 | 64 | 2 | 128 | 0.20 | 2 |
| PSM | 4 | 64 | 2 | 16 | 0.20 | 0 |
| MSL | 5 | 64 | 2 | 128 | 0.15 | 0 |
| GECCO | 5 | 32 | 1 | 128 | 0.15 | 1 |

These values reflect the current `detect_label/<DATASET>_script/FSRNet.sh` files. For network widths and maximum epoch counts not explicitly specified in the paper, follow the corresponding scripts. `num_epochs` sets the training limit; validation-loss-based early stopping may terminate a run earlier. For a single-GPU machine, change `--gpus` in the script to `0`.

Model defaults are defined in [FSRNet.py](./ts_benchmark/baselines/catch/FSRNet.py). Values supplied through `--model-hyper-params` in each `.sh` script override these defaults. To adjust an experiment, edit the corresponding dataset script and record the configuration used for that run.

## Training and Evaluation

Activate the environment and run the following commands from the repository root:

```bash
# SMD
bash scripts/multivariate_detection/detect_label/SMD_script/FSRNet.sh

# PSM
bash scripts/multivariate_detection/detect_label/PSM_script/FSRNet.sh

# MSL
bash scripts/multivariate_detection/detect_label/MSL_script/FSRNet.sh

# GECCO
bash scripts/multivariate_detection/detect_label/GECCO_script/FSRNet.sh
```

Each command runs all five seeds sequentially, performing training and evaluation for each run. To run all four datasets in sequence:

```bash
for dataset in SMD PSM MSL GECCO; do
  bash "scripts/multivariate_detection/detect_label/${dataset}_script/FSRNet.sh"
done
```

Experiment records and CSV reports are stored separately by dataset and seed:

```text
result/label/FSRNet/
├── SMD/
│   ├── seed_2019/
│   ├── seed_2020/
│   ├── seed_2021/
│   ├── seed_2022/
│   └── seed_2023/
├── PSM/
├── MSL/
└── GECCO/
```

Each run directory contains raw experiment records and a `test_report.*.csv` report. Retain all five runs when computing aggregate results across seeds.

## Baseline Models

The repository includes the following baselines and their main experiment scripts:

| Model | Script Filename |
| --- | --- |
| GDN | `GDN.sh` |
| AnomalyTrans | `AnomalyTransformer.sh` |
| TFAD | `TFAD.sh` |
| DCdetector | `DCdetector.sh` |
| TimesNet | `TimesNet.sh` |
| PatchTST | `PatchTST.sh` |
| iTransformer | `iTransformer.sh` |
| ModernTCN | `ModernTCN.sh` |
| CATCH | `CATCH.sh` |
| TFCAD | `TFCAD.sh` |

Each baseline uses the model configuration in its own script. Run the corresponding script to reproduce a baseline on a given dataset, for example:

```bash
bash scripts/multivariate_detection/detect_label/SMD_script/GDN.sh
bash scripts/multivariate_detection/detect_label/SMD_script/CATCH.sh
```

Baseline scripts for all four datasets in the paper use the same five seeds: `2019, 2020, 2021, 2022, 2023`.

## Repository Structure

```text
FSRNet/
├── README.md
├── FSRNet.pdf                         # Paper
├── FSRNet.png                         # Architecture figure
├── requirements.txt                   # Shared dependencies
├── requirements-tfcad.txt             # Additional TFCAD dependencies
├── config/                            # Experiment and evaluation configurations
├── dataset/                           # Preprocessed datasets
├── scripts/
│   ├── run_benchmark.py               # Unified experiment entry point
│   └── multivariate_detection/
│       └── detect_label/              # Main experiment scripts
└── ts_benchmark/
    ├── baselines/
    │   ├── catch/
    │   │   ├── FSRNet.py              # FSRNet training and inference
    │   │   ├── models/FSRNet_model.py # Network architecture
    │   │   ├── layers/                # Shared neural network layers
    │   │   └── utils/                 # Losses, early stopping, and model saving
    │   ├── self_impl/                 # GDN, TFAD, and other baselines
    │   ├── time_series_library/       # TimesNet, PatchTST, and iTransformer
    │   └── tfcad/                     # TFCAD implementation
    ├── data/                          # Data loading
    ├── evaluation/                    # Experiment evaluation
    └── report/                        # Result reporting
```

## Acknowledgments

This project builds on the [CATCH](https://github.com/decisionintelligence/CATCH) experiment framework and reuses selected models and shared components from [Time-Series-Library](https://github.com/thuml/Time-Series-Library). We thank the original authors for making their code and experimental resources publicly available.
