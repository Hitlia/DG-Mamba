# DG-Mamba: EEG Event Detection with Dynamic Graph Neural Networks

[![Paper](https://img.shields.io/badge/Paper-ArXiv%202507.12144-b31b1b)](https://arxiv.org/abs/2507.12144)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official implementation of **DG-Mamba: A State Space Model with Dynamic Graphic Neural Network for EEG Event Detection**, published in International Journal of Neural Systems.

## 📖 Overview

DG-Mamba is a novel deep learning framework that combines the selective state-space model **Mamba** with **Dynamic Graph Convolutional Networks** for efficient and accurate EEG event detection. The model addresses key challenges in EEG analysis:

- **Long-term dependencies** in EEG signals
- **Non-Euclidean spatial structure** of EEG electrodes  
- **Dynamic changes** in brain activity patterns
- **Large data volumes** requiring efficient processing

## 🚀 Key Features

- **Multiple Preprocessing Methods**: Support for rEEG, FFT, time-frequency maps, and raw data input
- **Flexible Model Architecture**: Modular design supporting DG-Mamba and traditional baselines
- **Dynamic Graph Learning**: Adaptive adjacency matrix learning with regularization
- **Multi-Dataset Support**: TUH (seizure detection), DOD-H (sleep staging), SEED (emotion recognition) datasets
- **Efficient Training**: PyTorch Lightning framework with distributed training support
- **Convenient Scripts**: Pre-configured shell scripts for all three datasets

## 📊 Performance Highlights

### Seizure Detection (TUSZ Dataset)
- **AUROC**: 0.931 ± 0.002
- **F1 Score**: 0.709 ± 0.010  
- **Accuracy**: 0.899 ± 0.003

### Sleep Stage Classification (DOD-H Dataset)  
- **F1 Score**: 0.889 ± 0.006
- **Kappa**: 0.825 ± 0.009
- **Accuracy**: 0.914 ± 0.003

## 🛠️ Installation

### Environment Requirements

**Critical: This code requires specific environment configuration due to Mamba dependencies:**

```bash
# Create conda environment with Python 3.7
conda create -n dg_mamba python=3.7
conda activate dg_mamba

# Install PyTorch 1.13.1 with CUDA 11.7
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117

# Install Mamba dependencies (download .whl files first)
pip install causal_conv1d-1.0.0+cu118torch1.13cxx11abiFALSE-cp37-cp37m-linux_x86_64.whl
pip install mamba_ssm-1.1.1+cu118torch1.13cxx11abiFALSE-cp37-cp37m-linux_x86_64.whl

# Install core dependencies
pip install pytorch-lightning==1.9.5
pip install torch-geometric
pip install h5py pandas einops transformers tqdm dotted-dict
```

### Manual Mamba Fix
After installation, modify `mamba_ssm/ops/selective_scan_interface.py`:
- Remove `None` parameters in `causal_conv1d_cuda` calls in `MambaInnerFn` class
- Ensure forward function has 4 parameters, backward has 5 parameters

## 📁 Project Structure

```
DG-Mamba/
├── train.py                 # Main training script
├── args.py                  # Command line arguments configuration
├── constants2.py            # Dataset constants and channel definitions
├── scripts2/                # Pre-configured shell scripts
│   ├── run_tuh.sh           # TUH seizure detection
│   ├── run_dodh.sh          # DOD-H sleep staging
│   └── run_seed.sh          # SEED emotion recognition
├── model2/                  # Model implementations
│   ├── graphs4mer.py          # Main DG-Mamba model
│   ├── s6.py                # S6/Mamba implementation
│   ├── dcrnn.py             # DCRNN baseline
│   ├── dcnn.py              # DenseCNN baseline
│   ├── lstm.py              # LSTM baseline
│   └── cnnlstm.py           # CNN-LSTM baseline
├── data2/                   # Data loading modules
│   └── datamodules/
│       ├── datamodule_tuh.py    # TUH dataset
│       ├── datamodule_dreem.py  # DOD-H dataset
│       └── datamodule_seed.py   # SEED dataset
└── utils2/                  # Utility functions
    ├── utils.py             # Evaluation metrics
    └── schedulers.py        # Learning rate schedulers
```

## 🚀 Quick Start

### Using Pre-configured Scripts (Recommended)

The `scripts2/` folder contains three ready-to-use shell scripts for different datasets:

```bash
# For seizure detection on TUH dataset
bash scripts2/run_tuh.sh

# For sleep staging on DOD-H dataset  
bash scripts2/run_dodh.sh

# For emotion recognition on SEED dataset
bash scripts2/run_seed.sh
```

### Data Preparation

1. **Download Datasets**:
   - TUH v2.0.1 for seizure detection
   - DOD-H for sleep stage classification
   - SEED for emotion recognition

2. **Update Paths in scripts or args.py**:
```bash
# In shell scripts, update these variables:
--raw_data_dir /path/to/raw/data/
--adj_mat_dir /path/to/adjacency/matrices/ 
--preproc_dir /path/to/preprocessed/data/
```

### Manual Training

```bash
# Train for seizure detection on TUH
python train.py \
  --dataset tuh \
  --model_name dg_mamba \
  --preprocess reeg \
  --do_train True \
  --gpu_id 0

# Train for sleep staging on DOD-H
python train.py \
  --dataset dodh \
  --model_name dg_mamba \
  --preprocess reeg \
  --do_train True \
  --gpu_id 0

# Train for emotion recognition on SEED
python train.py \
  --dataset seed \
  --model_name dg_mamba \
  --preprocess reeg \
  --do_train True \
  --gpu_id 0
```

### Testing

```bash
# Test with pretrained model using scripts
bash scripts2/run_tuh.sh  # Set --do_train False in script

# Or manually
python train.py \
  --dataset tuh \
  --model_name dg_mamba \
  --preprocess reeg \
  --do_train False \
  --load_model_path /path/to/checkpoint.ckpt
```

## ⚙️ Configuration

### Using Scripts for Easy Parameter Setup

The three shell scripts in `scripts2/` provide optimized configurations for each dataset:

**Script configurations:**
- `run_tuh.sh`: Optimized for seizure detection (binary classification)
- `run_dodh.sh`: Optimized for sleep stage classification (multi-class)  
- `run_seed.sh`: Optimized for emotion recognition

**Example script structure:**
```bash
#!/bin/bash
python train.py \
    --dataset tuh \
    --model_name dg_mamba \
    --preprocess reeg \
    --gpu_id 0 \
    --num_epochs 80 \
    --hidden_dim 128 \
    --lr_init 4e-4 \
    --train_batch_size 8 \
    --sampling_freq 1 \
    # ... dataset-specific parameters
```

### Key Parameters

**Data Configuration:**
- `--dataset`: tuh, dodh, seed
- `--preprocess`: reeg, fft, time_freq, no_pre
- `--sampling_freq`: 1 (for rEEG) or original frequency
- `--max_seq_len`: 12 (seconds for TUH), 30 (seconds for DOD-H)

**Model Configuration:**
- `--model_name`: dg_mamba, dcrnn, lstm, cnnlstm, dcnn
- `--temporal_model`: s6_block (for DG-Mamba)
- `--g_conv`: gine, gcn, gat, graphsage
- `--hidden_dim`: 128
- `--num_temporal_layers`: 4

**Training Configuration:**
- `--lr_init`: 4e-4
- `--train_batch_size`: 8
- `--num_epochs`: 80
- `--scheduler`: timm_cosine

## 🎯 Supported Models

### Primary Model
- **DG-Mamba**: Main model combining Mamba with dynamic graph convolutions

### Baseline Models
- **DCRNN**: Diffusion Convolutional RNN
- **LSTM**: Long Short-Term Memory
- **CNN-LSTM**: Convolutional + LSTM hybrid
- **DenseCNN**: Dense Convolutional Network

### Preprocessing Methods
- **rEEG**: Range-EEG feature extraction (recommended)
- **FFT**: Fast Fourier Transform
- **Time-Freq**: Time-frequency maps
- **Raw**: Raw EEG signals

## 📈 Results Reproduction

The code includes comprehensive evaluation with:
- Multiple random seeds for statistical significance
- Ablation studies for model components
- Comparison with state-of-the-art baselines
- Regularization loss analysis for graph learning

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{li2025dg-mamba,
  title={A State Space Model with Dynamic Graphic Neural Network for EEG Event Detection},
  author={Li, Xinying and Yan, Shengjie and Wu, Yonglin and Dai, Chenyun and Guo, Yao},
  journal={International Journal of Neural Systems},
  year={2025}
}
```

## ⚠️ Important Notes

1. **Environment Compatibility**: This code only works with Python 3.7 and PyTorch 1.13.1 due to Mamba dependencies
2. **CUDA Version**: Requires CUDA 11.8 but works with PyTorch compiled for CUDA 11.7
3. **Manual Fix Required**: Must modify Mamba source code after installation
4. **Data Paths**: Update all data paths in scripts or `args.py` before running
5. **Use Scripts**: Recommended to use the three pre-configured scripts in `scripts2/` for each dataset

## 🤝 Contributing

We welcome contributions! Please feel free to submit issues and pull requests.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Temple University Hospital for TUSZ dataset
- Dreem for DOD-H dataset  
- SEED dataset providers
- NVIDIA for computational resources
- Contributors and reviewers