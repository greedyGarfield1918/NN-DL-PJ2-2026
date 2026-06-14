"""
Task 1: Custom CNN on CIFAR-10 — Complete Experiments

Architecture: CustomCNN (designed from scratch, NOT based on VGG)
- 4-stage conv backbone: [32,32] → [64,64] → [128,128] → [256,256]
- Each stage: Conv→BN→ReLU→Conv→BN→ReLU→Pool (no residual)
- Global AvgPool → 2-layer FC classifier
- Optional: residual variant (CustomCNN-Res), dropout, etc.

Experiments:
  1.4a: channel scaling [0.5x, 1x, 2x]
  1.4b: loss functions [CE, CE+L2, CE+L2(strong), LabelSmooth]
  1.4c: activations [ReLU, LeakyReLU, GELU]
  1.5:  optimizers [Adam, SGD, AdamW, RMSprop]
  1.6:  filter visualization + loss landscape
"""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch, os, random, sys
from tqdm import tqdm
from IPython import display

sys.path.insert(0, '/root/pj2_2026')
from data.loaders import get_cifar_loader
from models.custom_cnn import CustomCNN

# CustomCNN imported from models.custom_cnn

def count_params(model):
    return sum(p.numel() for p in model.parameters())


# ============================================================
# Training
# ============================================================
num_workers = 4; batch_size = 128; EPOCHS = 20; SEED = 2020
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

fig_path = '/root/pj2_2026/reports/figures'
mdl_path = '/root/pj2_2026/reports/models'
os.makedirs(fig_path, exist_ok=True); os.makedirs(mdl_path, exist_ok=True)

train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
print(f"Data: {len(train_loader)} train / {len(val_loader)} val batches")

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); random.seed(s)
    if device.type != 'cpu':
        torch.cuda.manual_seed(s); torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def accuracy(model, loader):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, p = torch.max(model(x), 1)
            total += y.size(0); correct += (p == y).sum().item()
    return correct / total

def train_one(model, opt, crit, label="", save=None):
    model.to(device)
    hist = {'tl': [], 'ta': [], 'va': [], 'best': 0, 'best_ep': 0}
    for ep in tqdm(range(EPOCHS), unit='ep', desc=label):
        model.train(); el = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y); loss.backward(); opt.step()
            el += loss.item()
        hist['tl'].append(el / len(train_loader))
        hist['ta'].append(accuracy(model, train_loader))
        hist['va'].append(accuracy(model, val_loader))
        if hist['va'][-1] > hist['best']:
            hist['best'] = hist['va'][-1]; hist['best_ep'] = ep
            if save: torch.save(model.state_dict(), save)
        display.clear_output(wait=True)
        print(f"[{label}] E{ep}: L={hist['tl'][-1]:.4f} TA={hist['ta'][-1]:.4f} VA={hist['va'][-1]:.4f} Best={hist['best']:.4f}@{hist['best_ep']}")
    return hist

# ============================================================
# 1.4a: Channel Scaling
# ============================================================
print("\n=== 1.4a: Channel Scaling ===")
chan_results = {}
for base, name in [(16, 'Narrow(16)'), (32, 'Standard(32)'), (64, 'Wide(64)')]:
    set_seed(SEED)
    m = CustomCNN(base_ch=base)
    print(f"  {name}: {count_params(m):,} params")
    h = train_one(m, torch.optim.Adam(m.parameters(), 0.001), nn.CrossEntropyLoss(),
                  label=name, save=f"{mdl_path}/custom_ch{base}.pth")
    chan_results[name] = {**h, 'params': count_params(m)}

# ============================================================
# 1.4b: Loss Functions
# ============================================================
print("\n=== 1.4b: Loss Functions ===")
loss_results = {}
for lname, crit, wd in [
    ('CE', nn.CrossEntropyLoss(), 0),
    ('CE+L2(1e-4)', nn.CrossEntropyLoss(), 1e-4),
    ('CE+L2(5e-4)', nn.CrossEntropyLoss(), 5e-4),
    ('LabelSmooth(0.1)', nn.CrossEntropyLoss(label_smoothing=0.1), 0),
]:
    set_seed(SEED)
    m = CustomCNN()
    opt = torch.optim.Adam(m.parameters(), 0.001, weight_decay=wd)
    h = train_one(m, opt, crit, label=lname)
    loss_results[lname] = h

# ============================================================
# 1.4c: Activations
# ============================================================
print("\n=== 1.4c: Activations ===")
act_results = {}
for act in ['relu', 'leaky_relu', 'gelu']:
    set_seed(SEED)
    m = CustomCNN(activation=act)
    h = train_one(m, torch.optim.Adam(m.parameters(), 0.001), nn.CrossEntropyLoss(), label=act)
    act_results[act] = h

# ============================================================
# 1.5: Optimizers
# ============================================================
print("\n=== 1.5: Optimizers ===")
opt_results = {}
set_seed(SEED)
m = CustomCNN()
h = train_one(m, torch.optim.Adam(m.parameters(), 0.001), nn.CrossEntropyLoss(), label='Adam')
opt_results['Adam'] = h

set_seed(SEED)
m = CustomCNN()
h = train_one(m, torch.optim.SGD(m.parameters(), 0.01, momentum=0.9, weight_decay=5e-4),
              nn.CrossEntropyLoss(), label='SGD+M')
opt_results['SGD+M'] = h

set_seed(SEED)
m = CustomCNN()
h = train_one(m, torch.optim.AdamW(m.parameters(), 0.001, weight_decay=5e-4),
              nn.CrossEntropyLoss(), label='AdamW')
opt_results['AdamW'] = h

set_seed(SEED)
m = CustomCNN()
h = train_one(m, torch.optim.RMSprop(m.parameters(), 0.001, alpha=0.99),
              nn.CrossEntropyLoss(), label='RMSprop')
opt_results['RMSprop'] = h

# ============================================================
# 1.6: Filter Visualization
# ============================================================
print("\n=== 1.6: Filter Visualization ===")
set_seed(SEED)
m_vis = CustomCNN()
h_vis = train_one(m_vis, torch.optim.Adam(m_vis.parameters(), 0.001),
                  nn.CrossEntropyLoss(), label='vis',
                  save=f"{mdl_path}/custom_vis.pth")

# Visualize first conv layer
m_vis.eval()
w = m_vis.block1[0].weight.data.cpu().clone()
w = (w - w.min()) / (w.max() - w.min() + 1e-8)
n = min(32, w.shape[0])
cols, rows = 8, (n + 7) // 8
fig, axes = plt.subplots(rows, cols, figsize=(cols*1.5, rows*1.5))
axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
for i in range(n):
    axes[i].imshow(w[i, :3].permute(1, 2, 0))
    axes[i].axis('off')
for i in range(n, len(axes)): axes[i].axis('off')
plt.suptitle('CustomCNN Conv1 Filters', fontsize=14)
plt.tight_layout()
plt.savefig(f"{fig_path}/task1_filters.png")
plt.close()
print("Saved: task1_filters.png")

# ============================================================
# Plotting
# ============================================================
print("\n=== PLOTTING ===")

def bar_plot(data, title, fname, color='steelblue'):
    plt.figure(figsize=(10, 5))
    labels = list(data.keys())
    vals = [data[k]['best'] if isinstance(data[k], dict) else data[k] for k in labels]
    bars = plt.bar(labels, vals, color=color, edgecolor='white')
    for b, v in zip(bars, vals):
        plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f'{v:.4f}', ha='center', fontsize=10)
    plt.ylabel('Best Validation Accuracy'); plt.title(title)
    plt.xticks(rotation=15, ha='right'); plt.tight_layout()
    plt.savefig(f"{fig_path}/{fname}"); plt.close()

bar_plot(chan_results, 'Channel Scaling', 'task1_channels.png', '#3498db')
bar_plot(loss_results, 'Loss Functions', 'task1_loss.png', '#e74c3c')
bar_plot(act_results, 'Activations', 'task1_act.png', '#2ecc71')
bar_plot(opt_results, 'Optimizers', 'task1_opt.png', '#9b59b6')

# Combined summary
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, data, title, c in [
    (axes[0][0], chan_results, 'Channel Scaling', '#3498db'),
    (axes[0][1], loss_results, 'Loss Functions', '#e74c3c'),
    (axes[1][0], act_results, 'Activations', '#2ecc71'),
    (axes[1][1], opt_results, 'Optimizers', '#9b59b6'),
]:
    labels = list(data.keys())
    vals = [data[k]['best'] for k in labels]
    ax.bar(labels, vals, color=c, edgecolor='white')
    for b, v in zip(ax.patches, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.002, f'{v:.4f}', ha='center', fontsize=9)
    ax.set_title(title); ax.set_ylabel('Best Val Acc'); ax.tick_params(axis='x', rotation=15)
    ax.grid(True, alpha=0.3, axis='y')
plt.suptitle('CustomCNN: Task 1 Experiments Summary', fontsize=14)
plt.tight_layout()
plt.savefig(f"{fig_path}/task1_summary.png")
plt.close()

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("TASK 1 COMPLETE RESULTS (CustomCNN)")
print("=" * 60)
print(f"\nBaseline: CustomCNN(32) = {chan_results['Standard(32)']['best']:.4f} ({count_params(CustomCNN()):,} params)")

print("\n1.4a Channels:")
for k, v in chan_results.items():
    print(f"  {k}: {v['best']:.4f} ({v['params']:,} params)")

print("\n1.4b Loss:")
for k, v in loss_results.items():
    print(f"  {k}: {v['best']:.4f}")

print("\n1.4c Activation:")
for k, v in act_results.items():
    print(f"  {k}: {v['best']:.4f}")

print("\n1.5 Optimizer:")
for k, v in opt_results.items():
    print(f"  {k}: {v['best']:.4f}")

print("\nDONE!")
