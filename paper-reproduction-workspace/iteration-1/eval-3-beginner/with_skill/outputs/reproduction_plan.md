# Reproduction Plan: Deep Residual Learning (ResNet)

This plan breaks the paper reproduction into discrete, verifiable units. Each unit produces a specific output that can be compared against the paper.

---

## Phase 2: Code Search Results

### Official Implementations
- **Original (Caffe)**: https://github.com/KaimingHe/deep-residual-networks — official release by the first author
- **Torch Version**: https://github.com/facebook/fb.resnet.torch — released by Facebook
- **PyTorch (torchvision)**: `torchvision.models.resnet18()`, `.resnet34()`, etc. — built-in, well-tested

### Recommendation
For a beginner's first reproduction, we should use **PyTorch** for these reasons:
1. Clean, readable API perfect for learning
2. `torchvision` has built-in ResNet models as reference
3. CIFAR-10 is built into `torchvision.datasets`
4. ImageNet loading is well-supported
5. The community has many PyTorch ResNet-CIFAR10 implementations for reference
6. PyTorch is the most popular deep learning framework, so learning it is valuable

I recommend **implementing from scratch** (not just calling `torchvision.models`) because:
- You'll truly understand the architecture
- You can verify your implementation against torchvision's
- This is the educational goal of paper reproduction

Reference implementations (for cross-checking):
- https://github.com/akamaster/pytorch_resnet_cifar10 (popular, well-documented)
- https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py (official PyTorch)

---

## Phase 3: Environment Setup

### Recommended Stack

```
Python: 3.8+
PyTorch: 1.10+ (2.0+ recommended for GTX 1080 with CUDA 11.x)
CUDA: 11.x or 12.x
torchvision: matching PyTorch version
Additional: numpy, matplotlib, tensorboard (or wandb for experiment tracking)
```

### Installation Commands

```bash
# Create conda environment
conda create -n resnet_repro python=3.9 -y
conda activate resnet_repro

# Install PyTorch (CUDA 11.8 version, GTX 1080 compatible)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Additional tools
pip install matplotlib numpy tensorboard tqdm
```

### Verify Environment

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
# Should show: Tesla/GeForce GTX 1080
```

### Dataset Preparation

**CIFAR-10**: Automatic download via `torchvision.datasets.CIFAR10` (~170 MB)
**ImageNet**: Manual download from https://image-net.org/ (~150 GB for training). Since you have a single 1080, I recommend starting with CIFAR-10 and using pre-trained weights to validate ImageNet results.

---

## Phase 4: Reproducible Units

### UNIT A: CIFAR-10 Data Pipeline
**Goal**: Verify data loading, augmentation, normalization match paper spec.
**Output**: Batch of augmented images visualized.
**Paper reference**: Section 4.2 "CIFAR-10 and Analysis"
**Success criteria**: Per-channel mean ~0.491/0.482/0.447 after normalization, images are 32×32 with random flips.

### UNIT B: Basic Block Implementation
**Goal**: Implement the BasicBlock (2 conv layers + skip connection).
**Output**: Unit test verifying tensor shapes.
**Key details**:
- Conv2d(3×3, in_planes, out_planes, stride, padding=1, bias=False)
- BatchNorm2d after each conv
- ReLU after each BN (except last BN of block, which is before addition)
- Two cases: (a) identity shortcut (when in_planes==out_planes and stride==1), (b) 1×1 projection shortcut (otherwise)

### UNIT C: ResNet Backbone for CIFAR-10
**Goal**: Build the full ResNet architecture (20, 32, 44, 56, 110 layers) for CIFAR-10.
**Output**: Model that passes a dummy batch through.
**Key differences from ImageNet model**:
- conv1: 3×3 (not 7×7), stride 1, 16 filters
- No max pooling after conv1
- Three stage groups: {16, 32, 64} filters with n blocks each
- Final: average pooling → fc(10)

### UNIT D: Training Loop for CIFAR-10
**Goal**: Implement training with exact hyperparameters from paper.
**Output**: Training log with loss/error at each iteration.
**Hyperparameters to implement**:
- SGD, momentum=0.9, weight_decay=1e-4
- lr=0.1, decays at 32k and 48k iterations
- batch_size=128
- He initialization for all conv layers
- Cross-entropy loss

### UNIT E: Plain Network Baseline
**Goal**: Implement the same architecture WITHOUT skip connections (Plain-20, Plain-32, ...).
**Output**: Training curves for plain networks.
**Purpose**: Show the degradation problem (your curves should show plain-56 having HIGHER training error than plain-20).

### UNIT F: Figure 4 Reproduction
**Goal**: Train all ResNet depths (20, 32, 44, 56, 110) and all PlainNet depths on CIFAR-10, plot training and test error vs. iterations.
**Output**: A figure matching Figure 4 from the paper.
**Paper Figure 4 description**: Two subplots side by side — left shows plain nets training/test error, right shows ResNets training/test error. Thin lines = training error, thick lines = test error. x-axis = iterations (0-64k), y-axis = error rate.
**Estimated time on GTX 1080**: ~2-3 hours per model, ~15 models total = ~30 hours. Can be parallelized if multiple GPUs, but with one 1080, prioritize running overnight.

### UNIT G: ImageNet Data Pipeline
**Goal**: Set up ImageNet data loading with paper-specified augmentation.
**Output**: Verified data pipeline.
**Augmentation**: Scale to 256×256 → random 224×224 crop → random horizontal flip → color jitter (PCA noise).
**Test**: Center 224×224 crop (or 10-crop: center + 4 corners + flips).

### UNIT H: ImageNet ResNet Implementation
**Goal**: Build ResNet-18, 34, 50, 101, 152 for ImageNet.
**Output**: Models that match torchvision's implementation parameters.
**Validation**: Compare parameter count and output with torchvision models on same random input.

### UNIT I: ImageNet Training (ResNet-18 or ResNet-34)
**Goal**: Train one smaller model from scratch to validate Table 3.
**Output**: Top-1 and Top-5 error rates.
**Time estimate**: ~3-4 days on GTX 1080 for ResNet-18, ~5-7 days for ResNet-34.

### UNIT J: Tables 3 & 4 Reproduction
**Goal**: Compile results table.
**Output**: Table comparing your results with paper's Table 3 values.
**Strategy**: Since full ImageNet training for all depths is impractical on a single GTX 1080:
- Train ResNet-18 or ResNet-34 from scratch (prove you can)
- For ResNet-50/101/152: use torchvision pre-trained weights, validate on ImageNet val set, and compare with paper numbers
- Document any discrepancies

---

## Phase 5: Experiment Execution Plan

### Execution Order (Recommended)

```
Day 1:  Environment setup + CIFAR-10 pipeline (Unit A)
Day 2:  BasicBlock + ResNet backbone (Units B, C)
Day 3:  Training loop (Unit D) — verify on ResNet-20
Day 4:  Train Plain-20, Plain-32 (Unit E) — confirm degradation
Day 5-7: Train all ResNet depths on CIFAR-10 (Unit F)
Day 8:  Plot and verify Figure 4
Day 9:  ImageNet data pipeline setup (Unit G)
Day 10: ImageNet ResNet backbone (Unit H)
Day 11-15: Train ResNet-18 on ImageNet (Unit I)
Day 16: Validate pre-trained models for Table 3/4 (Unit J)
```

### Parallelization Note
Since the CIFAR-10 experiments are independent, you can run multiple depths in sequence overnight. The ImageNet runs will take most of the time.

---

## Phase 6: Validation Strategy

### For Figure 4 (CIFAR-10 Curves)

**Compare against paper's Figure 4** by eye first:
- Do plain-20 and plain-32 train normally?
- Does plain-56 show HIGHER training error than plain-20?
- Do all ResNet depths show decreasing test error with depth?
- Are final test error rates close to paper values?
  - ResNet-20: ~8.75%
  - ResNet-32: ~7.51%
  - ResNet-44: ~7.17%
  - ResNet-56: ~6.97%
  - ResNet-110: ~6.43%
  (These are approximate — the paper reports them in the text)

**Quantitative check**: Calculate final test error and compare with paper. Discrepancy > 5% relative (e.g., 8.75% vs 9.2%) should be investigated.

### For Table 3 (ImageNet Errors)

**Compare Top-1 and Top-5 error**:
- ResNet-18: ~27.88 / ~N/A
- ResNet-34: ~25.03 / ~7.76
- ResNet-50: ~22.85 / ~6.71
- ResNet-101: ~21.75 / ~6.05
- ResNet-152: ~21.43 / ~5.71

**Note**: Paper uses 10-crop testing. Single-crop will give slightly different numbers (~0.5% higher). Make sure to note this.

### Common Pitfalls to Check

1. **Weight initialization**: Using default PyTorch init vs. He/MSRA init makes a significant difference
2. **BatchNorm momentum**: Default PyTorch is 0.1, but some implementations use different values
3. **Data normalization**: Per-channel mean/std must match
4. **Learning rate schedule**: Must decay at exactly the right iterations
5. **Random seed**: While not critical for reproduction, set seeds for debugging consistency

---

## Summary: What We'll Actually Build

Due to hardware constraints (single GTX 1080 with 8GB VRAM), here's the realistic plan:

1. **Full from-scratch implementation**: CIFAR-10 with all 5 ResNet depths + plain baselines → produces Figure 4
2. **Partial from-scratch + pre-trained validation**: ImageNet with ResNet-18 from scratch (to prove the code works) + torchvision pre-trained models for ResNet-50/101/152 validation → produces approximate Table 3/4

Total estimated time: ~2 weeks of compute (can fit into ~1 week of calendar time by running experiments overnight and in parallel where possible).
