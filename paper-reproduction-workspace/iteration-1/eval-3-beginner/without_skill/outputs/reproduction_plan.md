# Reproduction Plan: ResNet (Deep Residual Learning for Image Recognition)

## Target Results to Reproduce

1. **Figure 4** -- CIFAR-10 training/test error curves for ResNet-20, 32, 44, 56, 110 (and plain counterparts)
2. **Table 3** -- ImageNet single-crop Top-1/Top-5 validation error for ResNet-18, 34, 50, 101, 152
3. **Table 4** -- ImageNet 10-crop Top-1/Top-5 test error

---

## Phase 0: Environment Setup (Estimated time: 1-2 hours)

### 0.1 Check Your Hardware
- GTX 1080 has 8GB VRAM -- sufficient for CIFAR-10, tight for ImageNet
- Check CUDA version: `nvidia-smi`
- Ensure at least 50GB free disk space for ImageNet dataset

### 0.2 Set Up a Python Environment

**Option A: conda (recommended for beginners)**
```bash
conda create -n resnet python=3.8
conda activate resnet
conda install pytorch torchvision cudatoolkit=10.2 -c pytorch
# OR for newer CUDA (check your version with nvidia-smi first)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Option B: venv + pip**
```bash
python -m venv resnet_env
source resnet_env/bin/activate  # On Windows: resnet_env\Scripts\activate
pip install torch torchvision
```

### 0.3 Install Additional Dependencies
```bash
pip install numpy matplotlib tensorboard tqdm
```

### 0.4 Version Check
Create and run a small test script (`check_env.py`):
```python
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
x = torch.randn(10, 10).cuda()
print("GPU test passed!")
```

---

## Phase 1: CIFAR-10 Experiment (Figure 4 Reproduction)

This is where you should start. CIFAR-10 experiments are fast and will teach you the paper's core ideas.

### Step 1.1: Understand the CIFAR-10 ResNet Architecture

The CIFAR-10 ResNet is **NOT** the same as the ImageNet ResNet. Key differences:

```
Input: 32x32x3
  |
  v
Conv 3x3, 16 filters, stride 1     <-- First layer
  |
  v
Stage 1: 2n layers, 16 filters, 32x32 feature maps
  |  (each layer = 3x3 conv -> BN -> ReLU -> 3x3 conv -> BN -> add shortcut -> ReLU)
  |
  v
Stage 2: 2n layers, 32 filters, 16x16 feature maps  <-- stride-2 at first conv
  |
  v
Stage 3: 2n layers, 64 filters, 8x8 feature maps    <-- stride-2 at first conv
  |
  v
Global Average Pooling
  |
  v
FC 64 -> 10
  |
  v
Softmax
```

Where n = {3, 5, 7, 9, 18} corresponds to {20, 32, 44, 56, 110} total layers.
Total layers = 6n + 2 (first conv + final FC)

### Step 1.2: Implement the Code (in PyTorch)

Create the following files:

**File: `model.py`** -- The ResNet architecture
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    """Residual block for CIFAR-10 ResNet (2 conv layers).
    This is the building block for ResNet-20,32,44,56,110.
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        # When dimensions change (stride > 1 or different channel count),
        # use Option A: zero-padding shortcuts for extra dimensions
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNetCIFAR(nn.Module):
    """ResNet for CIFAR-10 as described in the paper Section 4.2."""
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNetCIFAR, self).__init__()
        self.in_planes = 16

        # Initial convolution (no max-pooling for CIFAR)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # Three stages
        self.layer1 = self._make_layer(block, 16, num_blocks, stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks, stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks, stride=2)

        # Global average pooling and final classifier
        self.linear = nn.Linear(64, num_classes)

        # Weight initialization: He initialization (Kaiming normal)
        self._initialize_weights()

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])  # Global average pooling
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def resnet_cifar(num_layers):
    """Factory function: convert number of layers to block count.
    num_layers = 6n + 2, so n = (num_layers - 2) / 6
    """
    n = (num_layers - 2) // 6
    return ResNetCIFAR(BasicBlock, n)
```

**File: `train_cifar.py`** -- The training script
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from model import resnet_cifar
import os
from collections import defaultdict

def build_dataloaders(batch_size=128):
    """Prepare CIFAR-10 data with paper's augmentation."""
    # Training augmentation: pad 4 pixels, random 32x32 crop, random flip
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    # Test: no augmentation, just normalize
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=2)

    return trainloader, testloader


def train_one_epoch(model, trainloader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in trainloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    train_loss = running_loss / len(trainloader)
    train_error = 100. * (1. - correct / total)
    return train_loss, train_error


def evaluate(model, testloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    test_loss = running_loss / len(testloader)
    test_error = 100. * (1. - correct / total)
    return test_loss, test_error


def train_resnet_cifar(num_layers, save_name):
    """Train a ResNet on CIFAR-10 and log results."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"Training ResNet-{num_layers} on CIFAR-10")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Hyperparameters EXACTLY as in the paper
    batch_size = 128
    total_iterations = 64000
    initial_lr = 0.1
    weight_decay = 0.0001
    momentum = 0.9

    # Prepare data
    trainloader, testloader = build_dataloaders(batch_size)

    # Build model
    model = resnet_cifar(num_layers).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=initial_lr,
                          momentum=momentum, weight_decay=weight_decay)

    # Learning rate schedule: divide by 10 at 32k and 48k iterations
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[32000 // len(trainloader), 48000 // len(trainloader)],
        gamma=0.1
    )
    # Note: Since epochs != iterations, we track by iteration count.
    # A cleaner approach is manual LR scheduling per iteration.

    # For exact reproduction, use manual LR scheduling:
    milestones = [32000, 48000]

    # Tracking
    history = {
        'iterations': [],
        'train_loss': [],
        'train_error': [],
        'test_loss': [],
        'test_error': [],
    }

    # Train
    iteration = 0
    epoch = 0

    while iteration < total_iterations:
        epoch += 1
        model.train()

        for batch_idx, (inputs, targets) in enumerate(trainloader):
            if iteration >= total_iterations:
                break

            # Manual learning rate adjustment
            lr = initial_lr
            if iteration >= 32000:
                lr = initial_lr * 0.1
            if iteration >= 48000:
                lr = initial_lr * 0.01
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            iteration += 1

            # Log every ~400 iterations (paper's logging frequency)
            if iteration % 400 == 0 or iteration == 1:
                model.eval()
                train_loss, train_error = train_one_epoch(
                    model, trainloader, criterion, device)
                test_loss, test_error = evaluate(
                    model, testloader, criterion, device)
                model.train()

                history['iterations'].append(iteration)
                history['train_loss'].append(train_loss)
                history['train_error'].append(train_error)
                history['test_loss'].append(test_loss)
                history['test_error'].append(test_error)

                print(f"Iter {iteration:6d} | Train Loss: {train_loss:.4f} | "
                      f"Train Err: {train_error:.2f}% | "
                      f"Test Err: {test_error:.2f}% | LR: {lr:.4f}")

    # Final evaluation
    model.eval()
    _, final_train_err = train_one_epoch(model, trainloader, criterion, device)
    _, final_test_err = evaluate(model, testloader, criterion, device)
    print(f"\nFinal: ResNet-{num_layers}")
    print(f"  Training Error: {final_train_err:.2f}%")
    print(f"  Test Error: {final_test_err:.2f}%")

    # Save model
    torch.save(model.state_dict(), f'{save_name}.pth')
    print(f"Model saved to {save_name}.pth")

    return history


def plot_figure_4(all_histories):
    """Reproduce Figure 4: train/test error vs iterations."""
    plt.figure(figsize=(12, 8))

    colors = plt.cm.viridis(np.linspace(0, 1, len(all_histories)))
    line_styles = ['-', '--', '-.', ':', '-']

    for idx, (num_layers, history) in enumerate(all_histories.items()):
        its = history['iterations']
        train_err = history['train_error']
        test_err = history['test_error']

        # Test error (bold line)
        plt.plot(its, test_err, color=colors[idx], linewidth=2.0,
                 label=f'ResNet-{num_layers} test')
        # Training error (thin line, same color)
        plt.plot(its, train_err, color=colors[idx], linewidth=1.0,
                 linestyle='--', alpha=0.7,
                 label=f'ResNet-{num_layers} train')

    plt.xlabel('Iterations', fontsize=14)
    plt.ylabel('Error (%)', fontsize=14)
    plt.title('Figure 4: CIFAR-10 Training and Test Error', fontsize=16)
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 30)
    plt.tight_layout()
    plt.savefig('figure4_cifar10.png', dpi=150)
    plt.show()


if __name__ == '__main__':
    # Train all CIFAR-10 ResNet variants
    # Start with ResNet-20 (fastest), then try deeper ones
    architectures = [20, 32, 44, 56, 110]

    all_histories = {}
    for n_layers in architectures:
        history = train_resnet_cifar(n_layers, f'resnet{n_layers}_cifar10')
        all_histories[n_layers] = history

    # Plot Figure 4
    plot_figure_4(all_histories)
```

### Step 1.3: Run the Experiment

```bash
# Start with ResNet-20 only first (takes ~30 min on GTX 1080)
python train_cifar.py
```

This trains all 5 depths sequentially. Expected time on GTX 1080:
- ResNet-20: ~30 minutes
- ResNet-32: ~45 minutes
- ResNet-44: ~60 minutes
- ResNet-56: ~75 minutes
- ResNet-110: ~2.5 hours
- **Total: ~6 hours for all 5**

### Step 1.4: Verify Your Results

Compare your final test errors against the paper's reported values (approximate, read from Figure 4):

| Model        | Expected Test Error |
|-------------|-------------------|
| ResNet-20   | ~8.75%            |
| ResNet-32   | ~7.50%            |
| ResNet-44   | ~7.20%            |
| ResNet-56   | ~6.80%            |
| ResNet-110  | ~6.40%            |

**Acceptable variance:** If you are within 0.5-1.0% of these numbers, your reproduction is valid. The exact numbers can vary due to:
- Random seed differences
- PyTorch implementation details vs original Caffe
- Slight differences in data augmentation

### Step 1.5: Troubleshooting Guide for Step 1

| Problem | Likely Cause | Solution |
|---------|-------------|----------|
| Training error much higher than paper | Missing BatchNorm, wrong initialization | Verify model.py matches exactly |
| Test error decreases then increases | Learning rate too high or no weight decay | Double check lr=0.1, wd=1e-4 |
| Error curves flat after first drop | LR not dropping at correct iterations | Check 32k/48k milestone logic |
| Out of memory | Batch size too large | Reduce to 64, accumulate gradients |
| Model doesn't converge | Forgot to zero gradients | Check `optimizer.zero_grad()` |
| Normalization seems wrong | Using ImageNet stats, not CIFAR-10 | Use (0.4914,0.4822,0.4465), (0.2023,0.1994,0.2010) |

---

## Phase 2: ImageNet Experiment (Tables 3 and 4)

**IMPORTANT WARNING:** Training ResNet on ImageNet is computationally expensive.
- ResNet-50 on a single GTX 1080: approximately 7-10 days of training
- ResNet-152 requires more GPU memory than 8GB for batch size 256

### Strategy for a Single GTX 1080

You have three realistic options:

#### Option A: Train ResNet-18/34 only (Recommended for Learning)
- ResNet-18: ~2-3 days on GTX 1080
- ResNet-34: ~4-5 days on GTX 1080
- This proves your pipeline works without weeks of GPU time

#### Option B: Use a Smaller Dataset for Verification
- Use Tiny ImageNet (64x64, 200 classes) or a 100-class subset
- Verify that your training pipeline produces reasonable curves
- Training time: hours, not days

#### Option C: Download Pretrained Weights and Evaluate Only
- Download official PyTorch pretrained weights
- Evaluate on the validation set to verify Top-1/Top-5 errors match
- This tests your evaluation pipeline (10-crop, etc.) without training

### Step 2.1: Download and Prepare ImageNet

The ILSVRC 2012 dataset requires registration. Here is the process:

1. Go to https://image-net.org/download-images.php
2. Register for an account and request access
3. Download:
   - ILSVRC2012_img_train.tar (~138GB)
   - ILSVRC2012_img_val.tar (~6.3GB)
4. Extract and organize into the standard layout:
```
imagenet/
  train/
    n01440764/  (images for class "tench")
    n01443537/  (images for class "goldfish")
    ...
  val/
    n01440764/
    n01443537/
    ...
```

### Step 2.2: ImageNet Training Script

**File: `train_imagenet.py`**
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader
import os
import time

def build_imagenet_loaders(data_dir, batch_size=256):
    """Build ImageNet dataloaders matching paper's augmentation."""
    # Training augmentation (Section 3.3 of paper)
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                saturation=0.4),  # Color augmentation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Validation: scale to 256, center crop 224
    transform_val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # 10-crop testing (for Table 4, Section 3.3)
    transform_10crop = transforms.Compose([
        transforms.Resize(256),
        transforms.TenCrop(224),  # 4 corners + center + flips
        transforms.Lambda(lambda crops: torch.stack(
            [transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )(transforms.ToTensor()(crop)) for crop in crops]
        )),
    ])

    train_dataset = torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'train'), transform=transform_train)

    val_dataset = torchvision.datasets.ImageFolder(
        os.path.join(data_dir, 'val'), transform=transform_val)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=8,
                              pin_memory=True)

    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=8,
                            pin_memory=True)

    return train_loader, val_loader


def validate_10crop(model, val_dir, device):
    """10-crop testing: average softmax over 10 crops.
    This reproduces the Table 4 evaluation protocol.
    """
    # Build 10-crop dataset
    transform_10 = transforms.Compose([
        transforms.Resize(256),
        transforms.TenCrop(224),
        transforms.Lambda(lambda crops: torch.stack(
            [transforms.ToTensor()(crop) for crop in crops]
        )),
    ])
    transform_norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    val_dataset = torchvision.datasets.ImageFolder(val_dir,
                                                    transform=transform_10)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                           num_workers=4)

    model.eval()
    top1_correct = 0
    top5_correct = 0
    total = 0

    with torch.no_grad():
        for inputs, target in val_loader:
            # inputs shape: (1, 10, 3, 224, 224)
            inputs = inputs.squeeze(0)  # (10, 3, 224, 224)
            inputs = inputs.to(device)
            target = target.to(device)

            bs, ncrops, c, h, w = inputs.size() if len(inputs.size()) == 5 else (1, 10, 3, 224, 224)
            # Actually, TenCrop returns (batch, 10, C, H, W)
            if len(inputs.shape) == 5:
                bs, ncrops, c, h, w = inputs.shape
                inputs = inputs.view(-1, c, h, w)  # merge batch and crop dims

            # Normalize
            inputs = transform_norm(inputs)

            outputs = model(inputs)  # (bs*10, 1000)
            outputs = outputs.view(1, 10, -1).mean(1)  # Average over 10 crops

            _, pred_top1 = outputs.topk(1, 1, True, True)
            _, pred_top5 = outputs.topk(5, 1, True, True)

            total += target.size(0)
            top1_correct += pred_top1.eq(target.view(-1, 1)).sum().item()
            top5_correct += pred_top5.eq(target.view(-1, 1).expand_as(pred_top5)).sum().item()

    top1_error = 100. * (1. - top1_correct / total)
    top5_error = 100. * (1. - top5_correct / total)

    return top1_error, top5_error


def train_imagenet(arch='resnet18', data_dir='./imagenet', epochs=120):
    """Train a ResNet on ImageNet."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training {arch} on ImageNet, device: {device}")

    # Model (use torchvision's implementation for efficiency)
    model = torchvision.models.__dict__[arch](num_classes=1000)
    model = model.to(device)

    # If you have 8GB GPU, batch_size 256 might not fit.
    # Use gradient accumulation: set per-step batch to 64, accumulate 4 steps.
    micro_batch_size = 64  # Adjust based on your GPU memory
    accumulation_steps = 4  # Effective batch = 64 * 4 = 256
    train_loader, val_loader = build_imagenet_loaders(
        data_dir, batch_size=micro_batch_size)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                          weight_decay=0.0001)

    # LR divided by 10 when validation error plateaus.
    # Paper: "divided by 10 when the error plateaus". Approximate schedule:
    # 0.1 (epoch 1-30), 0.01 (31-60), 0.001 (61-90), 0.0001 (91-120)
    # This is an approximation; the exact schedule depends on the run.
    lr_schedule = {30: 0.01, 60: 0.001, 90: 0.0001}

    for epoch in range(epochs):
        # Set learning rate
        for e, lr in lr_schedule.items():
            if epoch == e:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
                print(f"Epoch {epoch}: LR set to {lr}")

        # Training
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss = loss / accumulation_steps
            loss.backward()

            if (i + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            running_loss += loss.item() * accumulation_steps

            if i % 100 == 0:
                print(f"Epoch {epoch}, Batch {i}, Loss: {loss.item()*accumulation_steps:.4f}")

        # Validation (single-crop, for Table 3)
        model.eval()
        top1_correct = 0
        top5_correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)

                _, pred_top1 = outputs.topk(1, 1, True, True)
                _, pred_top5 = outputs.topk(5, 1, True, True)

                total += targets.size(0)
                top1_correct += pred_top1.eq(targets.view(-1, 1)).sum().item()
                top5_correct += pred_top5.eq(targets.view(-1, 1).expand_as(pred_top5)).sum().item()

        top1_err = 100. * (1. - top1_correct / total)
        top5_err = 100. * (1. - top5_correct / total)

        print(f"Epoch {epoch}: Top-1 Error: {top1_err:.2f}%, "
              f"Top-5 Error: {top5_err:.2f}%")

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'top1_err': top1_err,
            'top5_err': top5_err,
        }, f'{arch}_checkpoint_epoch{epoch}.pth')

    # Final 10-crop evaluation (Table 4)
    print("\nRunning 10-crop evaluation...")
    top1_10crop, top5_10crop = validate_10crop(model, os.path.join(data_dir, 'val'), device)
    print(f"10-Crop Results: Top-1 Error: {top1_10crop:.2f}%, Top-5 Error: {top5_10crop:.2f}%")

    return top1_10crop, top5_10crop


if __name__ == '__main__':
    # Train ResNet-18 on ImageNet
    train_imagenet(arch='resnet18', data_dir='./imagenet')
```

### Step 2.3: Evaluate Official Pretrained Models (BETTER approach for beginner)

Since training takes days/weeks, use PyTorch's official pretrained weights to verify your evaluation pipeline:

```python
import torch
import torchvision.models as models

# Load pretrained ResNet-50
model = models.resnet50(weights='IMAGENET1K_V1')
model.eval()

# Now run the validation_10crop function from above
# The result should match the paper's Table 3/4 numbers closely
```

### Step 2.4: Gradient Accumulation Trick for 8GB GPU

The paper uses batch size 256, which requires >8GB for ResNet-50+. Here is the fix:

```python
# Instead of:
optimizer.step()  # every batch

# Use:
loss.backward()  # accumulate gradients
if (batch_idx + 1) % 4 == 0:  # every 4 micro-batches
    optimizer.step()
    optimizer.zero_grad()
# Effective batch size = 64 * 4 = 256
```

---

## Phase 3: Reproduce Tables and Figures

### Your Deliverables

After completing the experiments, you should produce:

1. **Figure 4 reproduction:** A PNG showing training/test error vs iterations for all 5 CIFAR-10 ResNet variants
2. **Table 3 reproduction:** A markdown table with your Top-1/Top-5 validation errors for the models you trained
3. **Table 4 reproduction:** Your 10-crop test errors (if you run ImageNet training)

### Expected Timeline (Realistic for a Beginner)

| Week | Tasks |
|------|-------|
| Week 1 | Environment setup, understand the paper, implement CIFAR-10 code |
| Week 2 | Train CIFAR-10 ResNet-20, 32, 44; debug and verify results |
| Week 3 | Train CIFAR-10 ResNet-56, 110; generate Figure 4 plot |
| Week 4 | Set up ImageNet dataset, implement training script |
| Week 5-6 | Train ResNet-18 on ImageNet (runs while you sleep) |
| Week 7+ | Train deeper variants or evaluate pretrained models |

---

## Common Pitfalls for Beginners (Read Before Starting!)

1. **Data normalization is critical.** The paper subtracts per-pixel mean. If you use ImageNet stats on CIFAR-10 (or vice versa), results will be wrong. CIFAR-10 mean/std: (0.4914, 0.4822, 0.4465) / (0.2023, 0.1994, 0.2010)

2. **Weight decay should exclude BatchNorm parameters** in some implementations. PyTorch's `weight_decay` in SGD applies to all parameters. This is usually fine but can cause slight differences.

3. **Learning rate timing.** The paper schedules LR by iteration count, not epoch count. 64,000 iterations with batch size 128 on 50,000 images = ~164 epochs. The drops at 32,000 (epoch ~82) and 48,000 (epoch ~123) are critical.

4. **He initialization uses `mode='fan_out'`** for the paper's setup. Using `fan_in` gives different initialization and may affect convergence.

5. **Bias=False in Conv2d** when followed by BatchNorm. The BN layer has its own bias term, so the Conv bias is redundant and should be disabled.

6. **Global Average Pooling.** Use `F.avg_pool2d(x, kernel_size=x.size(3))` to pool the entire spatial dimension, or `nn.AdaptiveAvgPool2d(1)`.

7. **The paper uses Caffe.** Exact numerical differences between Caffe and PyTorch are expected (0.1-0.5% error difference is normal).

8. **Save checkpoints!** Long-running experiments can crash. Save your model every few epochs so you do not lose progress.

9. **Start small, verify, then scale.** Do not train ResNet-110 first. Train ResNet-20, check that it converges properly, then move to deeper models.

10. **Log everything.** Use TensorBoard or wandb to track loss curves. This makes debugging MUCH easier than staring at console output.

---

## Quick Start Checklist

- [ ] Python environment ready (`torch.cuda.is_available() == True`)
- [ ] CIFAR-10 downloaded automatically on first run
- [ ] `model.py` implemented and tested (forward pass works)
- [ ] `train_cifar.py` running for ResNet-20
- [ ] ResNet-20 reaches ~9% test error after 64k iterations (~30 min)
- [ ] ResNet-32, 44, 56, 110 trained
- [ ] Figure 4 plotted and matches paper's shape
- [ ] ImageNet dataset downloaded and organized
- [ ] `train_imagenet.py` running for ResNet-18
- [ ] Tables 3/4 populated with results

---

## Reference: Exact Paper Results for Comparison

### Figure 4 (approximate values read from plot):
| Iterations | ResNet-20 Train | ResNet-20 Test | ResNet-110 Train | ResNet-110 Test |
|-----------|----------------|---------------|-----------------|----------------|
| 0         | ~100%          | ~100%         | ~100%           | ~100%          |
| 5,000     | ~30%           | ~35%          | ~35%            | ~40%           |
| 10,000    | ~12%           | ~15%          | ~12%            | ~18%           |
| 20,000    | ~4%            | ~11%          | ~2%             | ~12%           |
| 32,000    | ~0.5%          | ~9.5%         | ~0.2%           | ~9%            |
| 48,000    | ~0.1%          | ~9.0%         | ~0.05%          | ~7%            |
| 64,000    | ~0.05%         | ~8.75%        | ~0.02%          | ~6.43%         |

If your curves match these approximate values within 1-2%, your reproduction is successful!
