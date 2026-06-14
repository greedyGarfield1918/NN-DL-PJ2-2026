"""
Supplementary Experiments for Deeper Analysis
=============================================
Generates data for:
  A. Multi-seed statistical significance (BN comparison)
  B. Training dynamics (loss/gradient curves)
  C. Data augmentation comparison
  D. Learning rate scheduling
  E. BN position ablation (pre-activation vs post-activation)

Runs: 8 training runs × 20 epochs
Estimated time: ~12-15 min on RTX 4080 SUPER
"""

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os, sys, random
from tqdm import tqdm
from IPython import display

sys.path.insert(0, '/root/pj2_2026')
from models.vgg import VGG_A, VGG_A_BatchNorm, VGG_A_Configurable, get_number_of_parameters
from data.loaders import get_cifar_loader

# ============================================================
# Setup
# ============================================================
num_workers = 4
batch_size = 128
EPOCHS = 20

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

figures_path = '/root/pj2_2026/reports/figures'
models_path = '/root/pj2_2026/reports/models'
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
for X, y in train_loader:
    print(f"Data OK: X={X.shape}")
    break

def set_random_seeds(seed=0, dev='cpu'):
    np.random.seed(seed); torch.manual_seed(seed); random.seed(seed)
    if dev != 'cpu':
        torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def get_accuracy(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, pred = torch.max(model(x).data, 1)
            total += y.size(0); correct += (pred == y).sum().item()
    return correct / total

def train_detailed(model, optimizer, criterion, train_loader, val_loader,
                   scheduler=None, epochs_n=20, label="", record_grads=True):
    """Train with detailed per-epoch tracking of loss, acc, and gradient norms."""
    model.to(device)
    history = {
        'train_loss': [], 'train_acc': [], 'val_acc': [],
        'grad_norms': [],  # mean gradient norm per epoch
        'best_val_acc': 0, 'best_epoch': 0,
    }

    for epoch in tqdm(range(epochs_n), unit='epoch', desc=label):
        if scheduler is not None:
            scheduler.step()
        model.train()
        epoch_loss = 0
        epoch_grad_norms = []

        for data in train_loader:
            x, y = data; x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()

            # Record gradient norm (all parameters)
            if record_grads:
                total_gn = sum(p.grad.norm().item() ** 2
                               for p in model.parameters() if p.grad is not None) ** 0.5
                epoch_grad_norms.append(total_gn)

            optimizer.step()
            epoch_loss += loss.item()

        history['train_loss'].append(epoch_loss / len(train_loader))
        history['grad_norms'].append(np.mean(epoch_grad_norms) if epoch_grad_norms else 0)
        history['train_acc'].append(get_accuracy(model, train_loader))
        history['val_acc'].append(get_accuracy(model, val_loader))

        if history['val_acc'][-1] > history['best_val_acc']:
            history['best_val_acc'] = history['val_acc'][-1]
            history['best_epoch'] = epoch

        display.clear_output(wait=True)
        print(f"[{label}] E{epoch}: Loss={history['train_loss'][-1]:.4f} "
              f"Train={history['train_acc'][-1]:.4f} Val={history['val_acc'][-1]:.4f} "
              f"GNorm={history['grad_norms'][-1]:.2f}")

    print(f"[{label}] Best Val={history['best_val_acc']:.4f} @epoch {history['best_epoch']}")
    return history

all_results = {}

# ============================================================
# A: Multi-seed BN Comparison (Statistical Significance)
# ============================================================
print("\n" + "=" * 60)
print("A: MULTI-SEED BN COMPARISON")
print("=" * 60)

for seed in [2021, 2022]:
    for model_name, model_cls in [('VGG_A_noBN', VGG_A), ('VGG_A_BN', VGG_A_BatchNorm)]:
        key = f"{model_name}_seed{seed}"
        print(f"\n--- {key} ---")
        set_random_seeds(seed, str(device))
        m = model_cls()
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        history = train_detailed(m, opt, nn.CrossEntropyLoss(), train_loader, val_loader,
                                 epochs_n=EPOCHS, label=key)
        all_results[key] = history

# ============================================================
# B: Data Augmentation Comparison
# ============================================================
print("\n" + "=" * 60)
print("B: DATA AUGMENTATION")
print("=" * 60)

# Create augmented data loader
import torchvision.transforms as transforms
aug_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
aug_trainset = CIFAR10(root='./data/', train=True, download=False, transform=aug_transform)
aug_train_loader = DataLoader(aug_trainset, batch_size=128, shuffle=True, num_workers=4)

print(f"Augmented train loader: {len(aug_train_loader)} batches")

# Train with augmentation
set_random_seeds(2020, str(device))
m_aug = VGG_A_BatchNorm()
opt_aug = torch.optim.Adam(m_aug.parameters(), lr=0.001)
history_aug = train_detailed(m_aug, opt_aug, nn.CrossEntropyLoss(),
                             aug_train_loader, val_loader,
                             epochs_n=EPOCHS, label="BN+Augmentation")
all_results['BN_DataAug'] = history_aug

# ============================================================
# C: Learning Rate Scheduling
# ============================================================
print("\n" + "=" * 60)
print("C: LEARNING RATE SCHEDULING")
print("=" * 60)

# Cosine Annealing
set_random_seeds(2020, str(device))
m_cos = VGG_A_BatchNorm()
opt_cos = torch.optim.Adam(m_cos.parameters(), lr=0.001)
scheduler_cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cos, T_max=EPOCHS, eta_min=1e-5)
history_cos = train_detailed(m_cos, opt_cos, nn.CrossEntropyLoss(),
                             train_loader, val_loader,
                             scheduler=scheduler_cos, epochs_n=EPOCHS, label="BN+CosineLR")
all_results['BN_CosineLR'] = history_cos

# ============================================================
# D: BN Position Ablation (pre-activation vs post-activation)
# ============================================================
print("\n" + "=" * 60)
print("D: BN POSITION ABLATION (post-activation BN)")
print("=" * 60)

# Train VGG_A_BatchNorm but with BN placed AFTER activation
# (original has BN before activation: Conv→BN→ReLU)
# Alternative: Conv→ReLU→BN
class VGG_A_BN_PostAct(VGG_A_Configurable):
    """VGG-A with BN after activation (Conv→ReLU→BN)."""
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__(inp_ch, num_classes, channel_mult=1.0,
                         activation='relu', use_bn=True, use_dropout=False)
        # The parent class puts BN before activation by default.
        # We'll use a different construction approach.
        # Actually, let's rebuild manually.
        pass

# Build post-activation BN model manually
class VGG_A_BN_PostAct(nn.Module):
    """VGG-A with BN placed AFTER ReLU (Conv→ReLU→BN→Pool)."""
    def __init__(self, inp_ch=3, num_classes=10):
        super().__init__()
        def make_stage(in_ch, out_ch, double_conv=False):
            layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(True), nn.BatchNorm2d(out_ch)]
            if double_conv:
                layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU(True), nn.BatchNorm2d(out_ch)]
            layers.append(nn.MaxPool2d(2, 2))
            return nn.Sequential(*layers)

        self.stage1 = make_stage(inp_ch, 64)
        self.stage2 = make_stage(64, 128)
        self.stage3 = make_stage(128, 256, double_conv=True)
        self.stage4 = make_stage(256, 512, double_conv=True)
        self.stage5 = make_stage(512, 512, double_conv=True)

        self.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.stage1(x); x = self.stage2(x); x = self.stage3(x)
        x = self.stage4(x); x = self.stage5(x)
        return self.classifier(x.view(x.size(0), -1))

set_random_seeds(2020, str(device))
m_post = VGG_A_BN_PostAct()
print(f"Post-activation BN params: {get_number_of_parameters(m_post):,}")
opt_post = torch.optim.Adam(m_post.parameters(), lr=0.001)
history_post = train_detailed(m_post, opt_post, nn.CrossEntropyLoss(),
                              train_loader, val_loader,
                              epochs_n=EPOCHS, label="BN_PostAct")
all_results['BN_PostAct'] = history_post

# ============================================================
# E: Plotting — Comprehensive Visualizations
# ============================================================
print("\n" + "=" * 60)
print("PLOTTING COMPREHENSIVE VISUALIZATIONS")
print("=" * 60)

# E1: Training Dynamics Comparison (Loss + Gradient Norms)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Get baseline data from the fixed BN comparison (or use the seed=2021/2022 data)
# We'll use seed=2021 data since seed=2020 was already used in the main experiment
for ax_row, metric in [(0, 'train_loss'), (1, 'grad_norms')]:
    for ax_idx, (key1, key2, label1, label2) in enumerate([
        ('VGG_A_noBN_seed2021', 'VGG_A_BN_seed2021',
         'VGG-A (no BN)', 'VGG-A + BN')
    ]):
        if key1 in all_results and key2 in all_results:
            ax = axes[ax_row][0]
            ax.plot(all_results[key1][metric], 'b-', label=label1, linewidth=2, alpha=0.8)
            ax.plot(all_results[key2][metric], 'g-', label=label2, linewidth=2, alpha=0.8)
            ax.set_xlabel('Epoch'); ax.legend(); ax.grid(True, alpha=0.3)
            ax.set_title('Training Loss' if metric == 'train_loss' else 'Gradient Norm Evolution')

# E2: Multi-seed variance
ax = axes[0][1]
for model_name, color, label in [('VGG_A_noBN', 'blue', 'VGG-A (no BN)'), ('VGG_A_BN', 'green', 'VGG-A + BN')]:
    val_accs = []
    for seed in [2020, 2021, 2022]:
        key = f"{model_name}_seed{seed}"
        if key in all_results:
            val_accs.append(all_results[key]['val_acc'])
        # Also check if we have the original seed=2020 data
    if len(val_accs) >= 2:
        val_accs = np.array(val_accs)
        mean = val_accs.mean(axis=0)
        std = val_accs.std(axis=0)
        epochs = range(len(mean))
        ax.plot(epochs, mean, color=color, label=label, linewidth=2)
        ax.fill_between(epochs, mean - std, mean + std, alpha=0.2, color=color)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Accuracy')
ax.set_title('Multi-Seed Validation (mean ± std)')
ax.legend(); ax.grid(True, alpha=0.3)

# E3: Augmentation effect
ax = axes[1][1]
if 'BN_DataAug' in all_results:
    ax.plot(all_results['BN_DataAug']['val_acc'], 'orange', label='BN + DataAug', linewidth=2)
    ax.plot(all_results['VGG_A_BN_seed2021']['val_acc'], 'g-', label='BN (no Aug)', linewidth=2)
ax.set_xlabel('Epoch'); ax.set_ylabel('Validation Accuracy')
ax.set_title('Effect of Data Augmentation')
ax.legend(); ax.grid(True, alpha=0.3)

plt.suptitle('Training Dynamics and Statistical Analysis', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'supp_training_dynamics.png'))
plt.close()
print("Saved: supp_training_dynamics.png")

# E4: Innovation comparison — all enhancements vs baseline
plt.figure(figsize=(12, 6))
enhancements = {
    'Baseline (VGG-A+BN)': all_results.get('VGG_A_BN_seed2021', {}).get('best_val_acc', 0),
    'BN (Post-Act)': all_results.get('BN_PostAct', {}).get('best_val_acc', 0),
    'BN + DataAug': all_results.get('BN_DataAug', {}).get('best_val_acc', 0),
    'BN + CosineLR': all_results.get('BN_CosineLR', {}).get('best_val_acc', 0),
}
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
bars = plt.bar(range(len(enhancements)), list(enhancements.values()),
               color=colors[:len(enhancements)], edgecolor='white')
for bar, (name, val) in zip(bars, enhancements.items()):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
             f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.xticks(range(len(enhancements)), [n.replace(' ', '\n') for n in enhancements.keys()])
plt.ylabel('Best Validation Accuracy')
plt.title('Innovation Comparison: Enhancement Strategies')
plt.ylim(0.75, 0.90)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'supp_innovation_comparison.png'))
plt.close()
print("Saved: supp_innovation_comparison.png")

# E5: Per-epoch learning rate curves for scheduling comparison
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
if 'BN_CosineLR' in all_results:
    plt.plot(all_results['BN_CosineLR']['val_acc'], 'orange', label='CosineAnnealingLR', linewidth=2)
    plt.plot(all_results['VGG_A_BN_seed2021']['val_acc'], 'g-', label='Constant LR', linewidth=2)
plt.xlabel('Epoch'); plt.ylabel('Val Accuracy')
plt.title('LR Schedule: Cosine vs Constant')
plt.legend(); plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
if 'BN_PostAct' in all_results:
    plt.plot(all_results['BN_PostAct']['val_acc'], 'blue', label='BN Post-Activation', linewidth=2)
    plt.plot(all_results['VGG_A_BN_seed2021']['val_acc'], 'g-', label='BN Pre-Activation', linewidth=2)
plt.xlabel('Epoch'); plt.ylabel('Val Accuracy')
plt.title('BN Position: Pre vs Post Activation')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'supp_lr_bn_ablation.png'))
plt.close()
print("Saved: supp_lr_bn_ablation.png")

# ============================================================
# F: Statistical Summary
# ============================================================
print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)

for model_name, label in [('VGG_A_noBN', 'VGG-A (no BN)'), ('VGG_A_BN', 'VGG-A + BN')]:
    vals = []
    for seed in [2020, 2021, 2022]:
        key = f"{model_name}_seed{seed}"
        if key in all_results:
            vals.append(all_results[key]['best_val_acc'])
    if len(vals) >= 2:
        print(f"  {label}: {np.mean(vals):.4f} ± {np.std(vals):.4f} (n={len(vals)})")

for key in ['BN_DataAug', 'BN_CosineLR', 'BN_PostAct']:
    if key in all_results:
        print(f"  {key}: {all_results[key]['best_val_acc']:.4f}")

print("\nAll figures saved to:", figures_path)
print("DONE — Supplementary experiments complete!")
