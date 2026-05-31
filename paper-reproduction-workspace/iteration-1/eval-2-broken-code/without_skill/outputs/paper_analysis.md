# Paper Analysis: Fourier Neural Operator for Parametric Partial Differential Equations

**arXiv ID:** 2010.08895
**Venue:** ICLR 2021 (Oral)
**Authors:** Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar

---

## 1. Paper Summary

The Fourier Neural Operator (FNO) proposes a novel deep learning architecture for learning mappings between infinite-dimensional function spaces -- in other words, learning *operators* rather than functions. This is critical for solving parametric PDEs, where the solution operator maps an input function (e.g., initial condition, forcing term, or coefficient field) to the output solution function.

### 1.1 Core Idea

Traditional neural networks operate on finite-dimensional vectors. Neural operators generalize this to function spaces. The key insight of FNO is:

**Parametrize the integral kernel of the operator directly in Fourier space.** By applying the Fast Fourier Transform (FFT), the convolution integral becomes pointwise multiplication in frequency domain. The network then:

1. **Lifts** the input from a low-dimensional function value to a higher-dimensional channel space (P: R^{d_a} -> R^{d_v})
2. Applies **T Fourier layers**, each consisting of:
   - **Fourier component:** FFT -> truncate to `modes` low frequencies -> linear transform (R^{modes x d_v x d_v}) on those modes -> IFFT
   - **Local component:** a linear transformation W applied pointwise (1x1 convolution)
   - Additive skip connection and GeLU activation
3. **Projects** back to the output dimension (Q: R^{d_v} -> R^{d_u})

The Fourier layer update is:
```
v_{t+1}(x) = sigma( W * v_t(x) + F^{-1}(R * F(v_t))(x) )
```
where F is FFT, R is the learned weight tensor in Fourier space, and W is a local linear transform.

### 1.2 Key Properties

- **Resolution invariance:** The network learns in function space, so it can be trained at one resolution and evaluated at another (zero-shot super-resolution). This is Figure 3's main message.
- **Discretization convergence:** As mesh resolution increases, the learned operator converges to a continuum operator.
- **Efficiency:** FFT is O(N log N), much faster than the O(N^2) needed for naive integral kernel methods.

---

## 2. Datasets

The paper uses three canonical PDE problems:

### 2.1 Burgers' Equation (1D) -- Target for Table 1 and Figure 3

```
∂_t u + u ∂_x u = ν ∂_xx u,   x ∈ (0,1), t ∈ (0,1]
u(x, 0) = u_0(x)   (periodic boundary)
ν = 0.1
```

- **Input:** initial condition u_0(x) ~ N(0, 625(-Δ + 25I)^{-2}) (GRF)
- **Output:** solution u(x, 1) at final time t=1
- **Train size:** 1000 samples
- **Test size:** 200 samples
- **Resolutions:** s=256 (train), then evaluated at s={256, 512, 1024, 2048, 4096, 8192}
- **Resolution used for training in Table 1:** s=8192 (to approximate the "true" operator)

### 2.2 Darcy Flow (2D) -- Target for Figure 3

```
-∇·(a(x) ∇u(x)) = f(x),   x ∈ (0,1)^2
u(x) = 0   (Dirichlet boundary)
```

- **Input:** coefficient field a(x) (piecewise constant from Gaussian random field)
- **Output:** pressure field u(x)
- **Train size:** 1000, Test size: 200
- **Resolutions:** s=85x85 (train), evaluated at various resolutions

### 2.3 Navier-Stokes (2D) -- Additional Benchmark

Vorticity-streamfunction formulation on the torus.

---

## 3. Key Figures and Tables to Reproduce

### Table 1: Burgers Equation -- Relative L2 Error

Compares FNO against baselines including:
- **NN:** Simple fully-connected neural network
- **RBM:** Reduced Basis Method
- **GNO:** Graph Neural Operator
- **LNO/FNO:** Various Neural Operator variants
- **FNO-2D, FNO-3D:** variants of FNO

The target metric is **relative L2 error** on the Burgers equation test set. FNO achieves ~0.0049 depending on configuration.

### Figure 3: Error vs. Resolution

- **Left panel (a):** Burgers equation -- test error as resolution increases from 256 to 8192. FNO error remains nearly constant, while other methods (GNO, LNO, MGNO) degrade or fail at higher resolutions. This demonstrates **zero-shot super-resolution**.
- **Right panel (b):** Darcy flow -- similar resolution-invariance demonstration.
- **Key takeaway:** FNO's error stays flat (or even decreases slightly) as resolution increases, because the operator is learned in function space, not tied to a specific grid.

---

## 4. Methodology Details

### 4.1 Architecture Hyperparameters (Burgers)

| Parameter | Value |
|-----------|-------|
| Modes | 16 |
| Width (channels) | 64 |
| Number of Fourier layers | 4 |
| Activation | GeLU |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Step size for LR decay | 100 epochs |
| Gamma for LR decay | 0.5 |
| Epochs | 500 |
| Batch size | 20 |

### 4.2 Loss Function

Relative L2 loss:
```
L = ||u_pred - u_true||_2 / ||u_true||_2
```

### 4.3 Data Generation

For Burgers:
- Initial conditions sampled from Gaussian Random Field (GRF) with covariance 625(-Δ + 25I)^{-2}
- Solutions generated via numerical solver (split-step method or spectral solver)
- Data stored as .mat files

---

## 5. Official Code Repositories

There are **two key repositories:**

### 5.1 Original Repository (2010.08895 era)
- **URL:** https://github.com/zongyi-li/fourier_neural_operator
- **Status:** ARCHIVED -- redirects to the new `neuraloperator` library
- **Framework:** PyTorch with legacy-style scripts
- **Data:** Included as `.mat` files in the repo
- **Key scripts:** `fno_1d.py`, `fno_2d.py`, `fno_3d.py`

### 5.2 Current Maintained Library
- **URL:** https://github.com/neuraloperator/neuraloperator
- **Package:** `pip install neuraloperator`
- **Framework:** PyTorch with modern API, built on top of `torch-harmonics`
- **Status:** Actively maintained

### 5.3 Which One to Use for Reproduction?

For reproducing **exactly Table 1 and Figure 3**, use the **original repo** (archived version from around the ICLR 2021 period). The new library has API changes, different default hyperparameters, and uses `torch-harmonics` instead of direct FFT calls, which means the results won't match the paper numerically.

---

## 6. Common Environment Issues (Why the Code Fails)

The original FNO code was written in 2020-2021 with these typical issues:

### 6.1 PyTorch Version Conflicts
- The original code uses PyTorch 1.6-1.8 APIs
- `torch.fft` API changed significantly between PyTorch 1.6 and 1.7+
- Code may use `torch.rfft` (deprecated) instead of `torch.fft.rfft` (current)
- **Fix:** PyTorch >= 1.8.0 and adjust FFT calls, OR use PyTorch 1.6.0 exactly

### 6.2 h5py / MAT File Loading
- Training data is stored in `.mat` files loaded via `scipy.io.loadmat` or `h5py`
- Some `.mat` files are v7.3 format (HDF5-based), requiring `h5py`
- `h5py` versions 3.0+ have breaking API changes (string handling)
- **Fix:** Use `h5py >= 2.10, < 3.0` OR add `str()` calls to decode byte-strings in v3.0+

### 6.3 TensorLy Dependency
- The FNO code uses TensorLy for tensor factorization (in `fno_3d.py`)
- TensorLy may not be installed or has version conflicts
- **Fix:** `pip install tensorly` (the 3D Burgers model can be skipped for Table 1/Fig 3)

### 6.4 CUDA Version Mismatch
- The original code was tested with CUDA 10.2 / 11.0
- Newer drivers/GPUs may require CUDA 11.8+ or 12.x
- **Fix:** Match PyTorch version to your CUDA installation

### 6.5 Python Version
- The original code was written for Python 3.6-3.8
- Python 3.10+ may have issues with deprecated package APIs
- **Fix:** Use Python 3.8 or 3.9 with a clean virtual environment

### 6.6 Missing Data Files
- The data files might not be included in the cloned repository (Git LFS or separate download needed)
- The `data/` directory contains `.mat` files for Burgers, Darcy, Navier-Stokes
- **Fix:** Download data from the repository's releases or generate fresh using the provided data generation scripts

### 6.7 Import Structure
- The old repo uses relative imports within a package structure
- Running `python fno_1d.py` directly from the src directory may fail
- **Fix:** Run with `python -m` or add the repo root to PYTHONPATH

---

## 7. Recommended Environment Setup

```bash
# Create a clean conda environment
conda create -n fno-reprod python=3.8 -y
conda activate fno-reprod

# Install PyTorch (adjust CUDA version as needed)
conda install pytorch==1.8.1 torchvision cudatoolkit=11.1 -c pytorch -c conda-forge

# Install dependencies
pip install numpy==1.20.3 scipy==1.7.1 h5py==2.10.0 matplotlib==3.4.2 tensorly
pip install scikit-learn  # for some evaluation scripts
```

For modern GPUs (CUDA 12.x), use a modern PyTorch but apply API compatibility fixes (described in the reproduction plan).

---

## 8. Expected Results to Match

### Table 1 (Burgers, s=8192):
| Model | Relative L2 Error |
|-------|-------------------|
| NN | ~0.025 |
| RBM | ~0.095 |
| GNO | ~0.009 |
| LNO | ~0.009 |
| MGNO | ~0.008 |
| **FNO-2D** | **~0.0049** |
| FNO-3D | ~0.0045 |

The exact values may vary slightly due to random seed differences, but FNO should clearly outperform all baselines.

### Figure 3:
- Burgers (left): FNO error stays flat at ~0.005 as resolution increases from 256 to 8192
- Darcy (right): FNO error stays flat at ~0.01 as resolution increases
- Other methods (GNO, LNO, MGNO) show increasing error with resolution
