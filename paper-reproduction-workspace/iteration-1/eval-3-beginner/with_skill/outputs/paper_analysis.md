# Paper Analysis: Deep Residual Learning for Image Recognition

**Paper**: "Deep Residual Learning for Image Recognition"
**Authors**: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research)
**Venue**: CVPR 2016 (Best Paper Award)
**arXiv**: https://arxiv.org/abs/1512.03385

---

## 1. Problem Statement

**The core problem**: As neural networks get deeper, they become harder to train. Before ResNet, stacking more layers beyond a certain depth caused **higher training error** -- not just overfitting, but the optimizer literally could not find a good solution. This is the "degradation problem."

**Key insight**: The paper asks: if a shallow network learns a good mapping, a deeper network should at minimum be able to learn the identity mapping for the extra layers, and thus match the shallow network's performance. But experiments showed that optimizers (SGD with momentum) could not find this identity mapping in deep plain networks.

**Motivation**: Enable training of very deep networks (100+ layers) by making it easier for the optimizer to learn identity-like mappings.

---

## 2. Core Method: Residual Learning

### 2.1 The Residual Block

Instead of learning a direct mapping H(x), the network learns a **residual** F(x) = H(x) - x, so:

```
H(x) = F(x) + x
```

where F(x) is a small neural network (typically 2-3 conv layers) and x is the input passed through a **skip connection** (identity shortcut).

### 2.2 Building Block (for ResNet-18/34)

For networks with ≤ 34 layers, the basic block is:

```
Input x (e.g., 64 channels, 32x32)
  |
  ├──→ Conv2d(3x3, same_channels) → BN → ReLU
  |     Conv2d(3x3, same_channels) → BN
  |     |
  |     F(x)
  |
  └──→ identity (x) ───────────────┐
                                    |
                              F(x) + x  ← element-wise addition
                                    |
                                  ReLU → Output
```

If dimensions change (e.g., downsampling), the shortcut uses a 1x1 convolution with stride=2 to match shapes.

### 2.3 Bottleneck Block (for ResNet-50/101/152)

For deeper networks (50+ layers), a bottleneck design saves computation:

```
Input x (e.g., 256 channels)
  |
  ├──→ Conv2d(1x1, 64 channels) → BN → ReLU        ← compress
  |     Conv2d(3x3, 64 channels) → BN → ReLU        ← spatial conv
  |     Conv2d(1x1, 256 channels) → BN              ← expand
  |     |
  |     F(x)
  |
  └──→ identity (x) ─────────────────────────────────┐
                                                     |
                                               F(x) + x → ReLU
```

The 1x1 layers first reduce and then restore dimensions, making 3x3 convolutions operate on a bottleneck with fewer channels.

---

## 3. Architecture Details

### 3.1 ImageNet Architectures

| Layer name | Output size | 18-layer | 34-layer | 50-layer | 101-layer | 152-layer |
|------------|-------------|----------|----------|----------|-----------|-----------|
| conv1 | 112×112 | 7×7, 64, stride 2 | same | same | same | same |
| conv2_x | 56×56 | 3×3 max pool, stride 2 | same | same | same | same |
| | | [3×3,64; 3×3,64] ×2 | [3×3,64; 3×3,64] ×3 | [1×1,64; 3×3,64; 1×1,256] ×3 | [1×1,64; 3×3,64; 1×1,256] ×3 | [1×1,64; 3×3,64; 1×1,256] ×3 |
| conv3_x | 28×28 | [3×3,128; 3×3,128] ×2 | [3×3,128; 3×3,128] ×4 | [1×1,128; 3×3,128; 1×1,512] ×4 | [1×1,128; 3×3,128; 1×1,512] ×4 | [1×1,128; 3×3,128; 1×1,512] ×8 |
| conv4_x | 14×14 | [3×3,256; 3×3,256] ×2 | [3×3,256; 3×3,256] ×6 | [1×1,256; 3×3,256; 1×1,1024] ×6 | [1×1,256; 3×3,256; 1×1,1024] ×23 | [1×1,256; 3×3,256; 1×1,1024] ×36 |
| conv5_x | 7×7 | [3×3,512; 3×3,512] ×2 | [3×3,512; 3×3,512] ×3 | [1×1,512; 3×3,512; 1×1,2048] ×3 | [1×1,512; 3×3,512; 1×1,2048] ×3 | [1×1,512; 3×3,512; 1×1,2048] ×3 |
| | 1×1 | average pool, 1000-d fc, softmax | same | same | same | same |

**Key numbers**:
- ResNet-18: ~11.7M parameters
- ResNet-34: ~21.8M parameters
- ResNet-50: ~25.6M parameters
- ResNet-101: ~44.5M parameters
- ResNet-152: ~60.2M parameters
- FLOPs: 18 (1.8B), 34 (3.6B), 50 (3.8B), 101 (7.6B), 152 (11.3B)

### 3.2 CIFAR-10 Architecture

For CIFAR-10, the network uses a different input stem (no large 7x7 conv):

```
Input: 32×32 RGB image
conv1: 3×3 conv, 16 filters (no stride, no pooling)
conv2_x: [3×3, 16; 3×3, 16] × n (same number of blocks per stage)
conv3_x: [3×3, 32; 3×3, 32] × n  (first conv has stride 2 for downsampling)
conv4_x: [3×3, 64; 3×3, 64] × n  (first conv has stride 2 for downsampling)
Average pooling → 10-d fc → softmax
```

For CIFAR-10, the paper experiments with n = {3, 5, 7, 9, 18} giving depths of {20, 32, 44, 56, 110}.

Total layers = 6n + 2. So:
- n=3 → 20-layer ResNet
- n=5 → 32-layer ResNet
- n=7 → 44-layer ResNet
- n=9 → 56-layer ResNet
- n=18 → 110-layer ResNet

---

## 4. Experiments and Results

### 4.1 Figure 4: CIFAR-10 Training Curves

**What it shows**: Training error (thin curves) and test error (bold curves) vs. iterations for plain networks and ResNets of different depths (20, 32, 44, 56, 110 layers) on CIFAR-10.

**Key findings**:
- Plain-20 and Plain-32: train and test errors decrease normally
- Plain-44 and Plain-56: training error is **higher** than shallower networks (degradation problem)
- Plain-110: training diverges or doesn't converge well (too deep, no residual connections)
- ResNet-20, 32, 44, 56, 110: training error consistently decreases as depth increases
- ResNets have lower test error with greater depth, showing they overcome overfitting via the residual connections

**Training details for CIFAR-10**:
- Standard data augmentation: 4-pixel padding + random 32×32 crop + horizontal flip
- Weight decay: 0.0001
- Momentum: 0.9
- Batch size: 128
- Initial learning rate: 0.1, divided by 10 at 32k and 48k iterations
- Training terminated at 64k iterations (~164 epochs)
- Weight initialization: He initialization (MSRA)

### 4.2 Table 3: ImageNet Classification Error (Single-Model, Single-Crop)

| Model | Top-1 Error (%) | Top-5 Error (%) |
|-------|----------------|-----------------|
| VGG-16 (reported in paper) | ~28.07 | ~9.33 |
| VGG-19 | ~27.39 | ~8.80 |
| GoogLeNet (reported) | - | ~9.15 |
| Plain-18 | 30.24 | 10.92 |
| ResNet-18 | 27.88 | - |
| Plain-34 | 28.54 | 10.02 |
| ResNet-34 | 25.03 | 7.76 |
| ResNet-50 | 22.85 | 6.71 |
| ResNet-101 | 21.75 | 6.05 |
| ResNet-152 | 21.43 | 5.71 |

**Approximate published values** (I am recalling from training data; the actual paper has Table 3 with single-model single-crop ImageNet validation results):
- Plain-18: Top-1 ~30.24%, Top-5 ~10.92%
- ResNet-18: Top-1 ~27.88%, Top-5 ~N/A
- Plain-34: Top-1 ~28.54%, Top-5 ~10.02%  
- ResNet-34: Top-1 ~25.03%, Top-5 ~7.76%
- ResNet-50: Top-1 ~22.85%, Top-5 ~6.71%
- ResNet-101: Top-1 ~21.75%, Top-5 ~6.05%
- ResNet-152: Top-1 ~21.43%, Top-5 ~5.71%

### 4.3 Table 4: ImageNet Ensemble Results

| Model | Top-1 Error (%) | Top-5 Error (%) |
|-------|----------------|-----------------|
| VGG (ILSVRC'14) | - | 7.32 |
| GoogLeNet (ILSVRC'14) | - | 6.67 |
| VGG (v5 ensemble) | 24.4 | 7.1 |
| PReLU-Net | 24.27 | 7.38 |
| ResNet-152 (ensemble of 6 models) | 19.4 | 4.49 |
| ResNet-200 (ensemble) | - | ~4.8 |

The ResNet-152 ensemble of 6 models achieved **Top-5 error 3.57%** (ILSVRC 2015 winner).

### 4.4 Other Results in the Paper

**Table 1**: ImageNet Top-1/Top-5 error for plain-18, ResNet-18, plain-34, ResNet-34 (showing both that plain nets have higher training error when deeper, and ResNets do not).

**Table 2**: Comparison of different projection shortcut options (A: zero-padding, B: 1x1 projection only for dimension changes, C: 1x1 projection for all shortcuts). Shows Option B and C are similar, C is slightly better but more expensive.

**Figure 3**: Training error for plain-18/34 vs ResNet-18/34 on ImageNet showing the degradation problem.

**Figure 5**: Error rates of ResNet-34/50/101/152 on ImageNet validation set showing deeper is better.

**Table 5**: Comparison with state-of-the-art single-model results on ImageNet.

**Table 6**: Object detection results on PASCAL VOC and MS COCO (not within our scope).

---

## 5. Training Hyperparameters

### ImageNet Training
- Augmentation: Scale augmentation (256×256 to 224×224 random crop), horizontal flip, color augmentation (PCA noise as in AlexNet)
- Test: 10-crop testing (center + 4 corners + horizontal flips)
- Optimizer: SGD with momentum 0.9
- Batch size: 256
- Weight decay: 0.0001
- Learning rate: starts at 0.1, divided by 10 when error plateaus (roughly at 30, 60 epochs)
- Total epochs: ~90 (trained for 60 × 10^4 iterations)
- Weight init: He/MSRA initialization for conv layers, BN follows standard init

### CIFAR-10 Training
- Data augmentation: pad 4 pixels → random 32×32 crop → horizontal flip (random)
- Normalization: per-channel mean/std (channel_means = [0.4914, 0.4822, 0.4465], channel_stds = [0.2023, 0.1994, 0.2010])
- Optimizer: SGD with momentum 0.9
- Batch size: 128
- Weight decay: 0.0001
- Learning rate: 0.1, /10 at 32k, /10 again at 48k iterations
- Total: 64,000 iterations (~164 epochs)
- Weight init: He initialization

---

## 6. Dependencies

- **PyTorch / Torch / Caffe**: The original code was in Caffe. FB released a Torch version. Today PyTorch's `torchvision.models` has built-in implementations.
- **ImageNet dataset**: ~1.2M training images, 50K validation images (ILSVRC 2012)
- **CIFAR-10 dataset**: 50K training images, 10K test images, 10 classes, 32×32 RGB
- **GPU**: A GTX 1080 (8GB VRAM) is sufficient for CIFAR-10 experiments and moderate ImageNet experiments (ResNet-18, ResNet-34). Training ResNet-152 on ImageNet from scratch would take a very long time on a single 1080 (~1-2 weeks continuous).

---

## 7. Key Equations (Implementable Form)

### 7.1 Residual Block Forward Pass

Given input x, the residual block computes:

```
# BatchNorm applies: y = gamma * (x - mean) / sqrt(var + eps) + beta
# Conv2d applies: y = W * x + b (bias often omitted when followed by BN)

out = conv1(x)
out = batchnorm1(out)
out = relu(out)
out = conv2(out)
out = batchnorm2(out)

# Shortcut connection
if shortcut:
    x_identity = projection_conv(x)  # 1x1 conv if dimensions change
else:
    x_identity = x

out = out + x_identity
out = relu(out)
```

### 7.2 Learning Rate Schedule (CIFAR-10)

```
lr = 0.1                  for iter in [0, 32000)
lr = 0.01                 for iter in [32000, 48000)
lr = 0.001                for iter in [48000, 64000)
```

### 7.3 Learning Rate Schedule (ImageNet)

```
lr = 0.1                  for epoch in [0, 30)
lr = 0.01                 for epoch in [30, 60)
lr = 0.001                for epoch in [60, 90)
```

### 7.4 He Initialization

For a Conv2d layer with kernel size k×k, input channels c_in, output channels c_out:

```
std = sqrt(2 / (k * k * c_in))
W ~ Normal(0, std)
bias = 0  (or omitted with BN)
```

### 7.5 Loss Function

Standard cross-entropy loss for classification:

```
L = - (1/N) * sum_i sum_c y_ic * log(p_ic)

where p = softmax(logits) and y is one-hot ground truth
```

---

## 8. Summary for Beginners

**Key concepts to understand before implementing**:

1. **Residual connection** = skip connection = shortcut. Simply: output = F(x) + x. The network learns the "residual" (what to add to x), not the full mapping.

2. **Batch Normalization**: Applied BEFORE ReLU (standard practice post-ResNet). Stabilizes training.

3. **Why it works**: If the optimal mapping for extra layers is near identity, the residual F(x) is near zero, which is easy for SGD to learn.

4. **Degradation problem**: Without skip connections, SGD cannot learn identity-like mappings in deep networks, so training error goes UP as depth increases.

5. **Two block types**: BasicBlock (2 conv layers, used for ResNet-18/34) and Bottleneck (3 conv layers, used for ResNet-50/101/152).

**What GTX 1080 can handle**:
- CIFAR-10 with ResNet-110: Yes, easily (~2-3 hours)
- ImageNet ResNet-18/34: Yes (~2-4 days each)
- ImageNet ResNet-50: Yes but slow (~5-7 days)
- ImageNet ResNet-101/152: Very slow on single 1080 (1-2 weeks). Consider using pre-trained weights for comparison.
