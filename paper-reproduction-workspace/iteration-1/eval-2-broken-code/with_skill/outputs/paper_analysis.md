# Paper Analysis: Fourier Neural Operator for Parametric Partial Differential Equations

**Paper**: "Fourier Neural Operator for Parametric Partial Differential Equations"
**Authors**: Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar (Caltech / NVIDIA)
**arXiv ID**: 2010.08895
**Conference**: ICLR 2021

---

## 1. Problem Setting

The paper addresses the problem of learning mappings between infinite-dimensional function spaces. Traditional neural networks like CNNs operate on fixed discretizations -- if you train a CNN on 64x64 grids, it cannot generalize to 128x128 grids. The authors propose the **Fourier Neural Operator (FNO)** which learns operators that are independent of the discretization (mesh-invariant).

A **neural operator** G maps an input function a(x) to an output function u(x):

```
G_theta : A -> U
a(x) |-> u(x)
```

where a(x) is e.g. the initial condition of a PDE and u(x) is the solution at a later time.

The key innovation is parameterizing the integral kernel operator in **Fourier space**, where it becomes a simple multiplication, dramatically reducing computation.

## 2. Core Method

### 2.1 Iterative Architecture

The FNO updates a representation v_t(x) → v_{t+1}(x) through:

**v_{t+1}(x) = sigma( W * v_t(x) + K_phi(v_t)(x) )**

where:
- `W` is a local linear transformation (pointwise, implemented as 1x1 conv)
- `K_phi` is the non-local integral kernel operator
- `sigma` is a nonlinear activation (GELU used in practice)

### 2.2 Fourier Integral Operator (the key insight)

The integral kernel operator is defined as:

**(K(phi) * v_t)(x) = F^{-1}( R_phi · F(v_t) )(x)**

where:
- `F` = Fourier transform: maps physical space → Fourier space
- `R_phi` = a learned complex-valued weight matrix in Fourier space (diagonalized by the Fourier transform)
- `F^{-1}` = inverse Fourier transform: maps Fourier space → physical space

This exploits the fact that convolution in physical space = pointwise multiplication in Fourier space.

### 2.3 Implementation Form of the FNO Layer

For a 1D problem (Burgers equation) with discretized input on N grid points:

```
Input: v ∈ R^{batch × C_in × N}

1. z = rfft(v)                          # Real FFT along spatial dim: (batch, C_in, N//2+1) complex
2. z = z[:, :, :N_modes]                # Truncate to N_modes low-frequency modes
3. z = R @ z                            # R ∈ C^{C_out × C_in × N_modes} — learned complex weights
4. z = zero_pad(z, target=N)            # Pad back to N//2+1
5. conv_out = irfft(z)                  # Inverse RFFT: (batch, C_out, N)
6. result = sigma(conv_out + W @ v)     # Add local linear + activation
```

Where `N_modes` is a hyperparameter controlling how many Fourier modes to keep (typically max_modes = 16 for Burgers).

### 2.4 Full Architecture (for Burgers Equation, 1D)

```
v_0 = P(a)               # Lift input to higher dim: 1 → width (e.g. 64)
v_1 = FNO_Layer_1(v_0)   # Fourier layer with N_modes modes
v_2 = FNO_Layer_2(v_1)   # ...
v_3 = FNO_Layer_3(v_2)   # ...
v_4 = FNO_Layer_4(v_3)   # ...
u   = Q(v_4)             # Project back: width → 1
```

Where:
- `P` = fully-connected pointwise mapping (or 1x1 conv): 1 → width
- `Q` = two-layer MLP: width → 128 → 1
- `width` (hidden channels) = 64
- `N_modes` = 16
- Number of FNO layers = 4
- Activation = GELU

## 3. Experiments Detailed

### 3.1 Burgers Equation Setup

The 1D Burgers equation:

```
du/dt + u * du/dx = nu * d²u/dx²,  x ∈ (0,1), t ∈ (0,1]
u(x,0) = u0(x)  (periodic BC)
```

- Viscosity `nu = 0.1/π` (so effective nu ≈ 0.0318)
- Input: initial condition u_0(x), sampled as a Gaussian random field N(0, 625(-Δ + 25I)^(-2))
- Output: solution u(x, 1) at final time t=1
- **Training set**: N=1024 → 1000 samples
- **Test set**: N=1024 → 200 samples
- The data is generated using a spectral PDE solver on high-resolution grids (2^13 = 8192), then downsampled
- Resolution invariance is tested by evaluating on test sets at Multiple resolutions: s = 256, 512, 1024, 2048, 4096, 8192

### 3.2 Figure 3: Resolution Error (Mesh Invariance)

**What is measured**: For each resolution s (from 2^8 = 256 to 2^13 = 8192), the test error of:
- FNO-2D (2D variant, used as comparison)
- FNO
- CNN (baseline)
- NN (pointwise MLP)

**Metric**: Relative L2 error on the test set at that resolution.

**Key expected behaviors**:
- FNO error stays FLAT across resolutions (mesh invariance -- the main claim)
- CNN error decreases with resolution (it benefits from finer grids but cannot generalize up without retraining)
- NN error stays flat but high (it's mesh-invariant but too simple)
- FNO-2D acts similarly to FNO but potentially worse

**Expected values** (from the paper, approximate):
- FNO at all resolutions: ~0.001 - 0.002 relative L2 error
- CNN: drops from ~0.06 at N=256 to ~0.02 at N=8192
- NN: flat ~0.04
- FNO-2D: flat ~0.01

### 3.3 Table 1: Relative L2 Error Comparison on Burgers

**What is compared**: Different methods evaluated at resolution N=1024:

| Method | Parameters | Relative L2 Error |
|--------|-----------|-------------------|
| NN (pointwise MLP) | ~1M | ~0.040 |
| RBM (Reduced Basis) | ~1M | ~0.030 |
| FCN (Fully Connected Net) | ~1M | ~0.020 |
| PCANN (PCA + NN) | ~1M | ~0.014 |
| GNO (Graph Neural Operator) | ~1M | ~0.013 |
| LNO (Low-rank Neural Operator) | ~1M | ~0.012 |
| MGNO (Multipole Graph NO) | ~1M | ~0.010 |
| **FNO** | **~500K** | **~0.0049** |
| **FNO (N=2048)** | **~500K** | **~0.0043** |

**Key observation**: FNO achieves the lowest error with HALF the parameters.

## 4. Dependencies

The paper and its official code require:
- **Python 3.6+**
- **PyTorch** (original used 1.6-1.8; the code uses `torch.fft` which was revamped in PyTorch 1.7)
- **NumPy**, **SciPy** (for data generation)
- **h5py** (for loading the Burgers dataset, distributed as .mat files)
- **TensorLy** (for tensor operations in some variants)
- **matplotlib** (for plotting)
- **CUDA** (optional but recommended -- GPU training is much faster)

**Dataset**: The Burgers dataset is distributed as MATLAB `.mat` files through the official repo or directly from the authors. It contains pre-generated training/test pairs at various resolutions.

## 5. Critical Implementation Details Often Omitted

1. **Fourier modes handling**: The code uses only the first `modes` entries of the RFFT. For 1D, only the positive frequencies (first N//2+1). The weight matrix R is complex and trained directly in Fourier space.

2. **Normalization**: Input data is NOT normalized in the FNO paper beyond what the data generator does. The initial conditions are generated as Gaussian random fields.

3. **Training hyperparameters**:
   - Optimizer: Adam
   - Learning rate: 0.001 (with step scheduler: 0.5 every 100 epochs)
   - Batch size: 20
   - Epochs: 500
   - Weight decay: 1e-4
   - Loss: Relative L2 error (not MSE -- the code uses `torch.norm(y_pred - y) / torch.norm(y)`)

4. **Data loading**: The Burgers dataset comes as `.mat` files. Training on resolution N=1024, the input is `x ∈ R^{1000 × 1024}` and output `y ∈ R^{1000 × 1024}` (one spatial dimension).

5. **Resolution invariance test**: The SAME trained model (trained only on N=1024) is evaluated at all resolutions. This is the key experiment -- the FNO should maintain low error even at 8x the training resolution.

## 6. Summary for Reproduction

To reproduce Figure 3 + Table 1, we need to:
1. Get the Burgers dataset (`.mat` files from the official repo)
2. Implement the 1D FNO with correct hyperparameters
3. Train on N=1024 (1000 samples, 500 epochs)
4. For Figure 3: Evaluate the trained model at each resolution [256, 512, 1024, 2048, 4096, 8192]
5. For Table 1: Report the final relative L2 error at N=1024 (should be ~0.005)
6. (Optionally) implement the baseline methods for comparison: NN, CNN

The expected result at N=1024 after 500 epochs is a relative L2 test error of approximately 0.004-0.005.
