# Project 2: Neural Network Training on CIFAR-10 & Batch Normalization Analysis

**Course:** Neural Network and Deep Learning  
**Author:** Huang Zhu (23307140048)  
**Deadline:** June 14, 2026

## Project Structure

```
├── codes/src/
│   ├── train_custom_cnn.py          # Task 1: CustomCNN experiments
│   ├── VGG_Loss_Landscape.py        # Task 2: VGG-A BN comparison + loss landscape
│   ├── supplementary_experiments.py # Innovation: aug, cosineLR, BN ablation
│   ├── models/
│   │   ├── custom_cnn.py            # CustomCNN (Task 1 — designed from scratch)
│   │   └── vgg.py                   # VGG-A / VGG-A_BatchNorm / VGG_A_Configurable (Task 2)
│   ├── utils/
│   │   └── nn.py                    # Weight initialization (Kaiming / Xavier)
│   └── data/
│       └── loaders.py               # CIFAR-10 data loader
├── requirements.txt
└── README.md
```

## Dataset Setup

CIFAR-10 will be automatically downloaded by torchvision on first run, or you can manually place it:

1. Download from https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
2. Extract to `codes/src/data/`:
   ```
   codes/src/data/
   └── cifar-10-batches-py/
       ├── batches.meta
       ├── data_batch_1
       ├── ...
       └── test_batch
   ```

## Quick Start

```bash
pip install -r requirements.txt
```

### Task 1: CustomCNN
```bash
cd codes/src
python train_custom_cnn.py
```
Trains CustomCNN variants on CIFAR-10: channel scaling (Narrow/Standard/Wide), loss functions, activations, optimizers, and filter visualization.

### Task 2: VGG-A Batch Normalization
```bash
cd codes/src
python VGG_Loss_Landscape.py
```
VGG-A with vs without BN comparison, loss landscape analysis (4 learning rates), gradient predictiveness, and β-smoothness measurement.

### Innovation Experiments
```bash
cd codes/src
python supplementary_experiments.py
```
Multi-seed BN comparison, data augmentation, cosine LR scheduling, BN position ablation.

## Key Results

| Task | Model | Params | Val Acc |
|------|-------|--------|---------|
| Task 1 | CustomCNN Wide (base_ch=64) | 4.75M | **84.55%** |
| Task 1 | CustomCNN Standard + GELU | 1.21M | 82.91% |
| Task 2 | VGG-A + BN + Data Augmentation | 9.76M | **86.99%** |
| Task 2 | VGG-A + BN | 9.76M | 83.10% |
| Task 2 | VGG-A (no BN) | 9.75M | 77.25% |

## Links

- **Model Weights:** [Google Drive](https://drive.google.com/drive/folders/1iwvggUUZVuiXIxbm9uFT-_3CPtRdtoU8?usp=sharing)
- **Dataset:** CIFAR-10 (auto-downloaded via torchvision)
