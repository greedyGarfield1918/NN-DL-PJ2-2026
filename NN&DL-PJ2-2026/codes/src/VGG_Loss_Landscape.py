"""
Project 2: Neural Network and Deep Learning
Complete Experiment Suite for CIFAR-10 with VGG-A

Covers all required experiments:
  Task 1.2: Basic components (FC, Conv2D, Pooling, Activation)
  Task 1.3: Optional components (BN, Dropout)
  Task 1.4: Optimization strategies (channels, loss, activations)
  Task 1.5: Different optimizers comparison
  Task 1.6: Filter visualization & loss landscape
  Task 2.2: VGG-A with/without BN comparison
  Task 2.3: How BN helps optimization (loss landscape + gradient predictiveness)
"""

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
import numpy as np
import torch
import os
import random
from tqdm import tqdm as tqdm
from IPython import display

from models.vgg import VGG_A, VGG_A_BatchNorm, VGG_A_Configurable, get_number_of_parameters
from data.loaders import get_cifar_loader

# ============================================================
# Configuration
# ============================================================
num_workers = 4
batch_size = 128

# Paths for saving results
home_path = os.path.dirname(os.path.abspath(__file__))
figures_path = os.path.join(home_path, 'reports', 'figures')
models_path = os.path.join(home_path, 'reports', 'models')
os.makedirs(figures_path, exist_ok=True)
os.makedirs(models_path, exist_ok=True)

# Device setup - auto-select GPU
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if torch.cuda.is_available():
    gpu_id = 0
    device = torch.device(f"cuda:{gpu_id}")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(gpu_id)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.1f} GB")
else:
    device = torch.device("cpu")
    print("Device: CPU (no GPU)")

# ============================================================
# Data Loaders
# ============================================================
train_loader = get_cifar_loader(train=True)
val_loader = get_cifar_loader(train=False)
for X, y in train_loader:
    print(f"Train batch: {X.shape}, labels: {y.shape}")
    break

# ============================================================
# Helper Functions
# ============================================================

def set_random_seeds(seed_value=0, device_type='cpu'):
    """Set random seeds for reproducibility."""
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device_type != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_accuracy(model, data_loader):
    """Calculate classification accuracy."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in data_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total


def train(model, optimizer, criterion, train_loader, val_loader,
          scheduler=None, epochs_n=100, best_model_path=None,
          compute_gradient_predictiveness=False):
    """Train model, recording loss curves, accuracy, and optionally gradient metrics.

    Args:
        compute_gradient_predictiveness: if True, also compute β-smoothness
            and gradient predictiveness (for Task 2.3 items 2-3)

    Returns:
        dict with keys: losses_list, grads, learning_curve, train_acc, val_acc,
                        beta_smoothness (if compute_gradient_predictiveness)
    """
    model.to(device)
    learning_curve = [np.nan] * epochs_n
    train_accuracy_curve = [np.nan] * epochs_n
    val_accuracy_curve = [np.nan] * epochs_n
    max_val_accuracy = 0
    max_val_accuracy_epoch = 0
    batches_n = len(train_loader)

    losses_list = []
    grads = []
    beta_smoothness_list = []  # per-epoch β-smoothness values

    for epoch in tqdm(range(epochs_n), unit='epoch'):
        if scheduler is not None:
            scheduler.step()
        model.train()

        loss_list = []
        grad_list = []
        epoch_loss_sum = 0

        if compute_gradient_predictiveness:
            # Store params before update for gradient predictiveness
            old_params = [p.clone().detach() for p in model.parameters() if p.requires_grad]
            old_grads = []

        for batch_idx, data in enumerate(train_loader):
            x, y = data
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)

            loss_list.append(loss.item())
            epoch_loss_sum += loss.item()

            loss.backward()

            # Record gradient norm of last classifier layer
            last_weight = model.classifier[-1].weight
            if last_weight.grad is not None:
                grad_norm = last_weight.grad.clone().norm().item()
            else:
                grad_norm = 0.0
            grad_list.append(grad_norm)

            # Store gradients before update (for gradient predictiveness)
            if compute_gradient_predictiveness and batch_idx == 0:
                old_grads = [p.grad.clone().detach() if p.grad is not None
                             else torch.zeros_like(p)
                             for p in model.parameters() if p.requires_grad]

            optimizer.step()

        # Compute gradient predictiveness / β-smoothness for this epoch
        # Done as a separate eval step: perturb params along old gradient direction,
        # measure gradient change, then restore using stored original gradients
        if compute_gradient_predictiveness and len(old_grads) > 0:
            grad_norm_total = sum(g.norm().item() ** 2 for g in old_grads) ** 0.5
            if grad_norm_total > 0:
                eps = 0.1 / (grad_norm_total + 1e-8)

                # Get one batch for gradient computation
                data_iter = iter(train_loader)
                x_b, y_b = next(data_iter)
                x_b, y_b = x_b.to(device), y_b.to(device)

                # Save a copy of old_grads for parameter restoration
                # (p.grad will be overwritten by loss_b.backward())
                saved_grads = [g.clone().detach() for g in old_grads]

                model.eval()
                # Perturb along old gradient direction: θ → θ + ε·g_old
                with torch.no_grad():
                    param_list = [p for p in model.parameters() if p.requires_grad]
                    for p, g in zip(param_list, saved_grads):
                        p.add_(eps * g)

                # Compute gradient at perturbed point
                model.zero_grad()
                pred_b = model(x_b)
                loss_b = criterion(pred_b, y_b)
                loss_b.backward()
                new_grads = [p.grad.clone().detach() if p.grad is not None
                             else torch.zeros_like(p)
                             for p in param_list]

                # Restore parameters using SAVED old gradients (not p.grad!)
                with torch.no_grad():
                    for p, g in zip(param_list, saved_grads):
                        p.sub_(eps * g)

                # β ≈ ||∇L(θ + ε·∇L) - ∇L(θ)|| / ε·||∇L(θ)||
                grad_diff = sum(
                    (ng - og).norm().item() ** 2
                    for ng, og in zip(new_grads, old_grads)
                ) ** 0.5
                beta = grad_diff / (eps * grad_norm_total + 1e-8)
                beta_smoothness_list.append(beta)
            else:
                beta_smoothness_list.append(0.0)

            model.train()

        losses_list.append(loss_list)
        grads.append(grad_list)
        learning_curve[epoch] = epoch_loss_sum / batches_n

        # Accuracy evaluation
        train_acc = get_accuracy(model, train_loader)
        train_accuracy_curve[epoch] = train_acc
        val_acc = get_accuracy(model, val_loader)
        val_accuracy_curve[epoch] = val_acc

        # Save best model
        if val_acc > max_val_accuracy:
            max_val_accuracy = val_acc
            max_val_accuracy_epoch = epoch
            if best_model_path is not None:
                os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
                torch.save(model.state_dict(), best_model_path)

        # Progress display
        display.clear_output(wait=True)
        print(f"Epoch {epoch}: Loss={learning_curve[epoch]:.4f}, "
              f"Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

    print(f"Best Val Acc: {max_val_accuracy:.4f} at epoch {max_val_accuracy_epoch}")

    result = {
        'losses_list': losses_list,
        'grads': grads,
        'learning_curve': learning_curve,
        'train_acc': train_accuracy_curve,
        'val_acc': val_accuracy_curve,
        'max_val_acc': max_val_accuracy,
        'max_val_epoch': max_val_accuracy_epoch,
    }
    if compute_gradient_predictiveness:
        result['beta_smoothness'] = beta_smoothness_list

    return result


def plot_loss_landscape(min_curve, max_curve, title="Loss Landscape",
                        save_path=None):
    """Plot loss landscape with fill_between."""
    plt.figure(figsize=(10, 6))
    steps = range(len(min_curve))
    plt.plot(steps, min_curve, 'b-', label='Min Loss', linewidth=1)
    plt.plot(steps, max_curve, 'r-', label='Max Loss', linewidth=1)
    plt.fill_between(steps, min_curve, max_curve, alpha=0.3, color='purple')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path is None:
        save_path = os.path.join(figures_path, f"{title.replace(' ', '_').lower()}.png")
    plt.savefig(save_path)
    plt.close()
    return save_path


def visualize_filters(model, layer_name='features.0', save_path=None, top_n=32):
    """Visualize first-layer convolutional filters.

    Args:
        model: trained PyTorch model
        layer_name: name of conv layer to visualize
        save_path: path to save figure
        top_n: number of filters to show
    """
    model.eval()
    # Get the conv layer weights
    for name, module in model.named_modules():
        if name == layer_name:
            weights = module.weight.data.cpu().clone()
            break
    else:
        print(f"Layer '{layer_name}' not found!")
        return

    # Normalize weights for visualization
    w_min, w_max = weights.min(), weights.max()
    weights = (weights - w_min) / (w_max - w_min + 1e-8)

    n_filters = min(top_n, weights.shape[0])
    cols = 8
    rows = (n_filters + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for i in range(n_filters):
        # Take first 3 channels, convert to (H, W, C)
        filt = weights[i, :3].permute(1, 2, 0).numpy()
        axes[i].imshow(filt)
        axes[i].axis('off')
        axes[i].set_title(f'F{i}')

    for i in range(n_filters, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f'Conv1 Filters ({layer_name})', fontsize=14)
    plt.tight_layout()
    if save_path is None:
        save_path = os.path.join(figures_path, 'filter_visualization.png')
    plt.savefig(save_path)
    plt.close()
    print(f"Filter visualization saved to {save_path}")
    return save_path


def plot_bar_comparison(labels, values, title, ylabel, save_path, color='steelblue'):
    """Plot a bar chart for comparison experiments."""
    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, values, color=color, edgecolor='white')
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    return save_path


# ============================================================
# SETUP COMPLETE — BEGIN EXPERIMENTS
# ============================================================
EPOCHS_FAST = 15   # fewer epochs for comparison experiments
EPOCHS_FULL = 20   # full epochs for key experiments
SEED = 2020
results_summary = {}  # Store all results for final report

print("\n" + "=" * 70)
print("PROJECT 2: COMPLETE EXPERIMENT SUITE")
print("=" * 70)

# ============================================================
# Experiment 1: Different Channel Sizes (Task 1.4a)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 1: Different Number of Neurons/Filters (Task 1.4a)")
print("=" * 70)

channel_configs = {
    'Small (0.5x)': 0.5,
    'Standard (1x)': 1.0,
    'Large (2x)': 2.0,
}

exp1_results = {}
for name, mult in channel_configs.items():
    print(f"\n--- Training VGG_A with channel_mult={mult} ({name}) ---")
    set_random_seeds(SEED, str(device))
    model = VGG_A_Configurable(channel_mult=mult, use_bn=True)
    n_params = get_number_of_parameters(model)
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    result = train(model, optimizer, criterion, train_loader, val_loader,
                   epochs_n=EPOCHS_FAST,
                   best_model_path=os.path.join(models_path, f'vgg_ch{mult}.pth'))
    exp1_results[name] = {
        'val_acc': result['max_val_acc'],
        'params': n_params,
        'train_acc': max(result['train_acc']),
    }
    print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}, Params: {n_params:,}")

# Plot
labels = [f"{n}\n({exp1_results[n]['params']:,} params)" for n in channel_configs]
values = [exp1_results[n]['val_acc'] for n in channel_configs]
plot_bar_comparison(labels, values,
                    'Effect of Channel Size on Validation Accuracy',
                    'Best Validation Accuracy',
                    os.path.join(figures_path, 'exp1_channel_sizes.png'))
results_summary['1_channel_sizes'] = exp1_results

# ============================================================
# Experiment 2: Different Loss Functions (Task 1.4b)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 2: Different Loss Functions & Regularization (Task 1.4b)")
print("=" * 70)

loss_configs = {
    'CrossEntropy': {'criterion': nn.CrossEntropyLoss(), 'weight_decay': 0},
    'CE + L2 (wd=1e-4)': {'criterion': nn.CrossEntropyLoss(), 'weight_decay': 1e-4},
    'CE + L2 (wd=5e-4)': {'criterion': nn.CrossEntropyLoss(), 'weight_decay': 5e-4},
    'LabelSmoothing(0.1)': {'criterion': nn.CrossEntropyLoss(label_smoothing=0.1), 'weight_decay': 0},
}

exp2_results = {}
for name, config in loss_configs.items():
    print(f"\n--- Training with {name} ---")
    set_random_seeds(SEED, str(device))
    model = VGG_A_Configurable(channel_mult=1.0, use_bn=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001,
                                 weight_decay=config['weight_decay'])

    result = train(model, optimizer, config['criterion'], train_loader, val_loader,
                   epochs_n=EPOCHS_FAST)
    exp2_results[name] = {
        'val_acc': result['max_val_acc'],
        'train_acc': max(result['train_acc']),
    }
    print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}")

plot_bar_comparison(list(loss_configs.keys()),
                    [exp2_results[n]['val_acc'] for n in loss_configs],
                    'Effect of Loss Function on Validation Accuracy',
                    'Best Validation Accuracy',
                    os.path.join(figures_path, 'exp2_loss_functions.png'),
                    color='coral')
results_summary['2_loss_functions'] = exp2_results

# ============================================================
# Experiment 3: Different Activations (Task 1.4c)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 3: Different Activation Functions (Task 1.4c)")
print("=" * 70)

activation_configs = ['relu', 'leaky_relu', 'gelu']

exp3_results = {}
for act in activation_configs:
    print(f"\n--- Training with activation={act} ---")
    set_random_seeds(SEED, str(device))
    model = VGG_A_Configurable(channel_mult=1.0, activation=act, use_bn=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    result = train(model, optimizer, criterion, train_loader, val_loader,
                   epochs_n=EPOCHS_FAST)
    exp3_results[act] = {
        'val_acc': result['max_val_acc'],
        'train_acc': max(result['train_acc']),
    }
    print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}")

plot_bar_comparison(activation_configs,
                    [exp3_results[a]['val_acc'] for a in activation_configs],
                    'Effect of Activation Function on Validation Accuracy',
                    'Best Validation Accuracy',
                    os.path.join(figures_path, 'exp3_activations.png'),
                    color='mediumseagreen')
results_summary['3_activations'] = exp3_results

# ============================================================
# Experiment 4: Different Optimizers (Task 1.5)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 4: Different Optimizers (Task 1.5)")
print("=" * 70)

exp4_results = {}

# Adam (baseline)
print("\n--- Training with Adam ---")
set_random_seeds(SEED, str(device))
model = VGG_A_Configurable(channel_mult=1.0, use_bn=True)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
result = train(model, optimizer, nn.CrossEntropyLoss(), train_loader, val_loader,
               epochs_n=EPOCHS_FAST)
exp4_results['Adam'] = {'val_acc': result['max_val_acc'], 'train_acc': max(result['train_acc'])}
print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}")

# SGD + Momentum
print("\n--- Training with SGD + Momentum ---")
set_random_seeds(SEED, str(device))
model = VGG_A_Configurable(channel_mult=1.0, use_bn=True)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
result = train(model, optimizer, nn.CrossEntropyLoss(), train_loader, val_loader,
               epochs_n=EPOCHS_FAST)
exp4_results['SGD+Momentum'] = {'val_acc': result['max_val_acc'], 'train_acc': max(result['train_acc'])}
print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}")

# AdamW
print("\n--- Training with AdamW ---")
set_random_seeds(SEED, str(device))
model = VGG_A_Configurable(channel_mult=1.0, use_bn=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-4)
result = train(model, optimizer, nn.CrossEntropyLoss(), train_loader, val_loader,
               epochs_n=EPOCHS_FAST)
exp4_results['AdamW'] = {'val_acc': result['max_val_acc'], 'train_acc': max(result['train_acc'])}
print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}")

# RMSprop
print("\n--- Training with RMSprop ---")
set_random_seeds(SEED, str(device))
model = VGG_A_Configurable(channel_mult=1.0, use_bn=True)
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.99, weight_decay=1e-4)
result = train(model, optimizer, nn.CrossEntropyLoss(), train_loader, val_loader,
               epochs_n=EPOCHS_FAST)
exp4_results['RMSprop'] = {'val_acc': result['max_val_acc'], 'train_acc': max(result['train_acc'])}
print(f"  -> Best Val Acc: {result['max_val_acc']:.4f}")

plot_bar_comparison(list(exp4_results.keys()),
                    [exp4_results[o]['val_acc'] for o in exp4_results],
                    'Effect of Optimizer on Validation Accuracy',
                    'Best Validation Accuracy',
                    os.path.join(figures_path, 'exp4_optimizers.png'),
                    color='orchid')
results_summary['4_optimizers'] = exp4_results

# ============================================================
# Experiment 5: Filter Visualization (Task 1.6)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 5: Filter Visualization (Task 1.6)")
print("=" * 70)

# Train a fresh model and visualize its conv1 filters
set_random_seeds(SEED, str(device))
model_vis = VGG_A()
optimizer = torch.optim.Adam(model_vis.parameters(), lr=0.001)
print("Training model for filter visualization...")
result_vis = train(model_vis, optimizer, nn.CrossEntropyLoss(),
                   train_loader, val_loader, epochs_n=EPOCHS_FAST,
                   best_model_path=os.path.join(models_path, 'vgg_vis.pth'))

# Visualize first conv layer
visualize_filters(model_vis, layer_name='features.0',
                  save_path=os.path.join(figures_path, 'exp5_filters_conv1.png'))

# Also visualize last conv layer for comparison
visualize_filters(model_vis, layer_name='features.42',  # last conv in stage 5
                  save_path=os.path.join(figures_path, 'exp5_filters_lastconv.png'),
                  top_n=16)

results_summary['5_filter_vis'] = {'done': True}

# ============================================================
# Experiment 6: VGG-A with/without BN (Task 2.2) + Loss Landscape (Task 2.3.1)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 6: VGG-A with vs without BN (Task 2.2)")
print("=" * 70)

exp6_results = {}

# Train VGG_A (no BN) - full epochs
print("\n--- Training VGG_A (no BatchNorm) ---")
set_random_seeds(SEED, str(device))
model_no_bn = VGG_A()
print(f"Parameters: {get_number_of_parameters(model_no_bn):,}")
result_no_bn = train(model_no_bn, torch.optim.Adam(model_no_bn.parameters(), lr=0.001),
                     nn.CrossEntropyLoss(), train_loader, val_loader,
                     epochs_n=EPOCHS_FULL,
                     best_model_path=os.path.join(models_path, 'vgg_a_best.pth'),
                     compute_gradient_predictiveness=True)
exp6_results['VGG_A (no BN)'] = {
    'val_acc': result_no_bn['max_val_acc'],
    'train_acc': max(result_no_bn['train_acc']),
    'params': get_number_of_parameters(model_no_bn),
    'beta_smoothness': result_no_bn.get('beta_smoothness', []),
}

# Train VGG_A_BatchNorm - full epochs
print("\n--- Training VGG_A_BatchNorm (with BN) ---")
set_random_seeds(SEED, str(device))
model_bn = VGG_A_BatchNorm()
print(f"Parameters: {get_number_of_parameters(model_bn):,}")
result_bn = train(model_bn, torch.optim.Adam(model_bn.parameters(), lr=0.001),
                  nn.CrossEntropyLoss(), train_loader, val_loader,
                  epochs_n=EPOCHS_FULL,
                  best_model_path=os.path.join(models_path, 'vgg_bn_best.pth'),
                  compute_gradient_predictiveness=True)
exp6_results['VGG_A + BN'] = {
    'val_acc': result_bn['max_val_acc'],
    'train_acc': max(result_bn['train_acc']),
    'params': get_number_of_parameters(model_bn),
    'beta_smoothness': result_bn.get('beta_smoothness', []),
}

# Plot accuracy comparison
print("\n--- Plotting Accuracy Comparison ---")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
axes[0].plot(result_no_bn['train_acc'], 'b-', label='VGG-A (no BN)', linewidth=2)
axes[0].plot(result_bn['train_acc'], 'g-', label='VGG-A + BN', linewidth=2)
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].set_title('Training Accuracy'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].plot(result_no_bn['val_acc'], 'b-', label='VGG-A (no BN)', linewidth=2)
axes[1].plot(result_bn['val_acc'], 'g-', label='VGG-A + BN', linewidth=2)
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
axes[1].set_title('Validation Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.suptitle('Accuracy: With vs Without Batch Normalization')
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'exp6_bn_accuracy_comparison.png'))
plt.close()

results_summary['6_bn_comparison'] = exp6_results

# ============================================================
# Experiment 7: Loss Landscape (Task 2.3.1)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 7: Loss Landscape — Multiple Learning Rates (Task 2.3.1)")
print("=" * 70)

learning_rates = [1e-3, 2e-3, 1e-4, 5e-4]
exp7_data = {}

for model_type, model_class, label in [
    ('vgg_a', VGG_A, 'VGG-A (no BN)'),
    ('vgg_bn', VGG_A_BatchNorm, 'VGG-A + BN'),
]:
    print(f"\n--- Computing Loss Landscape for {label} ---")
    loss_curves = []
    for lr_val in learning_rates:
        print(f"  Training with lr={lr_val}")
        set_random_seeds(SEED, str(device))
        m = model_class()
        opt = torch.optim.Adam(m.parameters(), lr=lr_val)
        r = train(m, opt, nn.CrossEntropyLoss(), train_loader, val_loader,
                  epochs_n=EPOCHS_FULL)
        loss_curves.append(r['learning_curve'])

    # Compute min/max curves
    n_steps = min(len(c) for c in loss_curves)
    min_curve, max_curve = [], []
    for step in range(n_steps):
        step_losses = [c[step] for c in loss_curves if step < len(c) and not np.isnan(c[step])]
        min_curve.append(min(step_losses) if step_losses else np.nan)
        max_curve.append(max(step_losses) if step_losses else np.nan)

    exp7_data[model_type] = {'min_curve': min_curve, 'max_curve': max_curve}

    plot_loss_landscape(min_curve, max_curve,
                        title=f"Loss Landscape: {label}",
                        save_path=os.path.join(figures_path, f'exp7_loss_landscape_{model_type}.png'))

# Side-by-side comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, (model_type, label) in zip(axes, [('vgg_a', 'VGG-A (no BN)'), ('vgg_bn', 'VGG-A + BN')]):
    data = exp7_data[model_type]
    steps = range(len(data['min_curve']))
    ax.plot(steps, data['min_curve'], 'b-', label='Min Loss', linewidth=1)
    ax.plot(steps, data['max_curve'], 'r-', label='Max Loss', linewidth=1)
    color = 'purple' if model_type == 'vgg_a' else 'green'
    ax.fill_between(steps, data['min_curve'], data['max_curve'], alpha=0.3, color=color)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
    ax.set_title(label); ax.legend(); ax.grid(True, alpha=0.3)
plt.suptitle('Loss Landscape Comparison: BN vs No BN')
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'exp7_loss_landscape_comparison.png'))
plt.close()

results_summary['7_loss_landscape'] = exp7_data

# ============================================================
# Experiment 8: Gradient Predictiveness (Task 2.3 items 2-3)
# ============================================================
print("\n" + "=" * 70)
print("EXPERIMENT 8: Gradient Predictiveness & β-Smoothness (Task 2.3 items 2-3)")
print("=" * 70)

# Data already collected from Experiment 6 with compute_gradient_predictiveness=True
beta_no_bn = exp6_results['VGG_A (no BN)']['beta_smoothness']
beta_bn = exp6_results['VGG_A + BN']['beta_smoothness']

# Plot β-smoothness over epochs
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
epochs_bn = range(len(beta_no_bn))
epochs_bn2 = range(len(beta_bn))
plt.plot(epochs_bn, beta_no_bn, 'b-', label='VGG-A (no BN)', linewidth=2)
plt.plot(epochs_bn2, beta_bn, 'g-', label='VGG-A + BN', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('β-Smoothness (lower = smoother)')
plt.title('Gradient Predictiveness: β-Smoothness')
plt.legend()
plt.grid(True, alpha=0.3)

# Also compare the mean β-smoothness
plt.subplot(1, 2, 2)
means = [np.mean(beta_no_bn), np.mean(beta_bn)]
stds = [np.std(beta_no_bn), np.std(beta_bn)]
bars = plt.bar(['VGG-A\n(no BN)', 'VGG-A\n+ BN'], means, yerr=stds,
               color=['#3498db', '#2ecc71'], edgecolor='white', capsize=10)
for bar, val in zip(bars, means):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.ylabel('Mean β-Smoothness')
plt.title('Average Gradient Smoothness')
plt.grid(True, alpha=0.3, axis='y')

plt.suptitle('Gradient Predictiveness Analysis (Task 2.3 items 2-3)')
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'exp8_gradient_predictiveness.png'))
plt.close()

# Also compute gradient variation (item 3: max difference in gradient over distance)
print("\n--- Computing Gradient Variation (max gradient difference) ---")
grad_variation = {}
for model_type, model_class, label in [
    ('vgg_a', VGG_A, 'VGG-A (no BN)'),
    ('vgg_bn', VGG_A_BatchNorm, 'VGG-A + BN'),
]:
    print(f"  Computing for {label}")
    set_random_seeds(SEED, str(device))
    m = model_class()
    m.to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)

    # Take one batch, compute gradients, move along grad direction, compute again
    data_iter = iter(train_loader)
    x, y = next(data_iter)
    x, y = x.to(device), y.to(device)

    m.train()
    opt.zero_grad()
    pred = m(x)
    loss = nn.CrossEntropyLoss()(pred, y)
    loss.backward()
    grads_0 = [p.grad.clone().detach() for p in m.parameters() if p.grad is not None]
    grad_norm = sum(g.norm().item() ** 2 for g in grads_0) ** 0.5

    # Move a small step and check gradient change
    grad_changes = []
    for eps_scale in [0.01, 0.05, 0.1, 0.5, 1.0]:
        eps = eps_scale / (grad_norm + 1e-8)
        # Move params
        with torch.no_grad():
            for p, g in zip([p for p in m.parameters() if p.requires_grad], grads_0):
                p.add_(-eps * g)
        # Compute new gradients
        opt.zero_grad()
        pred2 = m(x)
        loss2 = nn.CrossEntropyLoss()(pred2, y)
        loss2.backward()
        grads_new = [p.grad.clone().detach() for p in m.parameters() if p.grad is not None]
        # Gradient difference
        grad_diff = sum((gn - go).norm().item() ** 2 for gn, go in zip(grads_new, grads_0)) ** 0.5
        grad_changes.append(grad_diff / (grad_norm + 1e-8))
        # Restore params
        with torch.no_grad():
            for p, g in zip([p for p in m.parameters() if p.requires_grad], grads_0):
                p.add_(eps * g)

    grad_variation[model_type] = grad_changes

# Plot gradient variation
plt.figure(figsize=(10, 5))
eps_scales = [0.01, 0.05, 0.1, 0.5, 1.0]
plt.plot(eps_scales, grad_variation['vgg_a'], 'b-o', label='VGG-A (no BN)', linewidth=2, markersize=8)
plt.plot(eps_scales, grad_variation['vgg_bn'], 'g-s', label='VGG-A + BN', linewidth=2, markersize=8)
plt.xlabel('Step Size (ε)')
plt.ylabel('||∇L(θ - ε·∇L) - ∇L(θ)|| / ||∇L(θ)||')
plt.title('Gradient Variation over Distance (Task 2.3 item 3)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(figures_path, 'exp8_gradient_variation.png'))
plt.close()

results_summary['8_gradient_predictiveness'] = {
    'beta_smoothness': {'no_bn': beta_no_bn, 'bn': beta_bn},
    'grad_variation': grad_variation,
}

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY")
print("=" * 70)

print("\n--- Task 1.4a: Channel Sizes ---")
for name, r in exp1_results.items():
    print(f"  {name:<20} Params: {r['params']:>10,}  Val Acc: {r['val_acc']:.4f}")

print("\n--- Task 1.4b: Loss Functions ---")
for name, r in exp2_results.items():
    print(f"  {name:<25} Val Acc: {r['val_acc']:.4f}")

print("\n--- Task 1.4c: Activations ---")
for name, r in exp3_results.items():
    print(f"  {name:<15} Val Acc: {r['val_acc']:.4f}")

print("\n--- Task 1.5: Optimizers ---")
for name, r in exp4_results.items():
    print(f"  {name:<15} Val Acc: {r['val_acc']:.4f}")

print("\n--- Task 2.2: BN Comparison ---")
for name, r in exp6_results.items():
    print(f"  {name:<20} Params: {r['params']:>10,}  Val Acc: {r['val_acc']:.4f}")

print(f"\n--- Task 2.3: Gradient Predictiveness ---")
print(f"  VGG-A (no BN): mean β-smoothness = {np.mean(beta_no_bn):.1f}")
print(f"  VGG-A + BN:    mean β-smoothness = {np.mean(beta_bn):.1f}")

print(f"\nAll figures saved to: {figures_path}")
print(f"All models saved to: {models_path}")
print("\n" + "=" * 70)
print("ALL EXPERIMENTS COMPLETE!")
print("=" * 70)
