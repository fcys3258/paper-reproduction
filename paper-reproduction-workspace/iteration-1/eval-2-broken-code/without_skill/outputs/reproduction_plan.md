# Reproduction Plan: FNO Paper (arxiv 2010.08895)

**Targets:** Table 1 (Burgers Relative L2 Error) and Figure 3 (Error vs. Resolution)
**Total Estimated Time:** 2-4 hours (including training)
**Reproducibility Level:** Medium-High (exact numerical match may vary; trends and conclusions are robust)

---

## Overview of Reproduction Pipeline

```
[1. Environment Setup] --> [2. Acquire Code & Data] --> [3. Code Diagnosis]
    --> [4. Fix Environment Errors] --> [5. Understand the Training Script]
    --> [6. Train FNO on Burgers] --> [7. Evaluate: Table 1]
    --> [8. Zero-shot Super-resolution: Figure 3] --> [9. Verify & Plot]
```

---

## Unit 1: Environment Setup

**Goal:** Create a compatible Python environment that will run the FNO code without import or API errors.

**Steps:**

### 1.1 Create a fresh conda environment
```bash
conda create -n fno-paper python=3.9 -y
conda activate fno-paper
```

### 1.2 Install PyTorch with appropriate CUDA
First check your CUDA version:
```bash
nvidia-smi  # note CUDA version (e.g., 11.8 or 12.1)
```

For CUDA 11.x (older GPUs):
```bash
pip install torch==1.13.1+cu117 torchvision --extra-index-url https://download.pytorch.org/whl/cu117
```

For CUDA 12.x (newer GPUs, recommended for RTX 30/40 series):
```bash
pip install torch torchvision  # this will install the latest CUDA 12-compatible version
```

**Rationale:** We use PyTorch 1.13+ or 2.x because the original PyTorch 1.6 is incompatible with modern CUDA drivers. We will fix the FFT API changes in Unit 4.

### 1.3 Install core dependencies
```bash
pip install numpy==1.23.5 scipy==1.10.1 h5py==3.8.0 matplotlib==3.7.1
pip install tensorly  # for tensor factorization utilities
```

### 1.4 Install data-handling dependencies
```bash
pip install scikit-learn  # for evaluation utilities
```

### 1.5 Verification checkpoint
```python
python -c "
import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
import numpy; print('NumPy:', numpy.__version__)
import scipy; print('SciPy:', scipy.__version__)
import h5py; print('h5py:', h5py.__version__)
import matplotlib; print('Matplotlib:', matplotlib.__version__)
import tensorly; print('TensorLy:', tensorly.__version__)
"
```

**Expected output:** All imports succeed, CUDA reports True (if GPU available).

---

## Unit 2: Acquire Code and Data

**Goal:** Get the correct version of the code and all required data files.

### 2.1 Clone the original repository (archived version)
```bash
cd /path/to/workspace
git clone https://github.com/zongyi-li/fourier_neural_operator.git
cd fourier_neural_operator
```

### 2.2 Check out a known-good commit
The repository has been heavily restructured over time. Check out a commit close to the ICLR 2021 publication:
```bash
git log --oneline --all | head -20  # inspect available versions
# Target: commit from early 2021 (e.g., around Feb-Mar 2021)
# Check the README/paper for the exact tag if available
git checkout <commit_hash>
```

### 2.3 Verify data directory
```bash
ls data/  # should contain folders like burgers/, darcy/, navier_stokes/
```

**Key data files to look for:**
- `data/burgers/burgers_data_R10.mat` -- Burgers equation dataset (or similar naming)
- `data/burgers/burgers_Z121.mat` -- alternatively named data file
- These are the training/testing pairs generated from Gaussian random fields

### 2.4 If data is missing

**Option A:** Download from the original repo's data releases or Google Drive links (check the README).

**Option B:** The repo includes data generation scripts. Generate fresh data:
```bash
cd utilities
python generate_data.py  # or similar script name
```
This will generate new random realizations, which means your numerical results will differ from the paper, but the relative trends (and FNO's superiority) will remain consistent.

### 2.5 Alternative: use the modern `neuraloperator` library
```bash
pip install neuraloperator
```
This provides a clean API but may use different defaults. We proceed with the original repo for exact paper reproduction.

---

## Unit 3: Codebase Diagnosis

**Goal:** Understand the code structure and identify each file's purpose.

### 3.1 Key source files

```
fourier_neural_operator/
├── fno_1d.py          # FNO for 1D problems (Burgers) -- MAIN FILE FOR TABLE 1
├── fno_2d.py          # FNO for 2D problems (Darcy Flow)
├── fno_3d.py          # FNO for 3D problems (Navier-Stokes)
├── models/
│   ├── FNO1d.py       # FNO1d layer implementation
│   ├── FNO2d.py       # FNO2d layer implementation
│   └── ...
├── utilities.py       # Data loading, training loops, metrics
├── LpLoss.py          # Relative L2 loss implementation
├── data/
│   ├── burgers/       # Burgers .mat files
│   └── darcy/         # Darcy .mat files
└── configs/
    └── ...            # Hyperparameter configs (if present)
```

### 3.2 Critical code path for Burgers/Figure 3
1. `fno_1d.py` is the entry point
2. It loads data from `data/burgers/` using scipy/h5py
3. It instantiates FNO1d with modes, width, etc.
4. It trains for N epochs, logging train/test error
5. It evaluates on higher-resolution grids for Figure 3

### 3.3 Identify potential breakage points
Read through the import statements and FFT calls to identify what needs fixing:
- Import `torch.rfft` usage (deprecated)
- `.mat` file reading (h5py version issues)
- `tensorly` import (may be optional)
- Hardcoded paths

Run a first attempt and record the error stack trace:

```bash
python fno_1d.py 2>&1 | tee error_log.txt
```

---

## Unit 4: Fix Common Environment Errors

**Goal:** Patch the code to run correctly with modern PyTorch/dependencies.

### 4.1 FFT API Migration (MOST COMMON ISSUE)

**Problem:** The original code uses deprecated FFT APIs:
```python
# OLD (PyTorch 1.6, deprecated in 1.7+)
torch.rfft(x, signal_ndim=1, normalized=False, onesided=True)
torch.irfft(x, signal_ndim=1, normalized=False, onesided=True)

# NEW (PyTorch 1.8+)
torch.fft.rfft(x, dim=-1, norm='backward')
torch.fft.irfft(x, dim=-1, norm='backward')
```

**Fix pattern for FNO1d.py (in models/):**

```python
# Replace:
def compl_mul1d(a, b):
    # a: (batch, channel, modes) complex
    # b: (channel, channel, modes) complex
    return torch.einsum('bix,iox->box', a, b)

# In the forward method, replace:
x_ft = torch.fft.rfft(x, dim=-1)
# ... apply weight ...
x = torch.fft.irfft(out_ft, dim=-1, n=x.shape[-1])
```

The key change: the current `torch.fft.rfft` only returns half the spectrum (one-sided), so the spectral weight matrix should be `(in_channels, out_channels, modes)` where `modes` is the number of positive frequencies.

### 4.2 h5py String Handling

**Problem:** h5py 3.0+ returns bytes instead of strings for string attributes.

```python
# OLD (h5py 2.x -- worked fine)
# NEW (h5py 3.x -- need decoding)
# When loading .mat files with scipy.io.loadmat:
data = scipy.io.loadmat('file.mat')
# If using h5py directly:
with h5py.File('file.mat', 'r') as f:
    key = f['key'][()].decode('utf-8') if isinstance(f['key'][()], bytes) else key
```

The original repo uses `scipy.io.loadmat()`, which is generally fine for v5 MAT-files. If the data is in v7.3 format (HDF5), switch to `h5py`:

```python
import h5py
f = h5py.File('burgers_data_R10.mat', 'r')
a = f['a'][:]  # input: initial conditions
u = f['u'][:]  # output: solutions
f.close()
```

### 4.3 CUDA Out-of-Memory
The higher resolutions for Figure 3 (4096, 8192) may OOM on consumer GPUs.
**Fix:** Reduce batch size or use CPU for inference at those resolutions.

### 4.4 Deprecated PyTorch Functions
```python
# OLD: torch.symeig (removed in 1.9+)
# NEW: torch.linalg.eigh
```

### 4.5 Python 3.9+ Compatibility
- `np.bool` -> `bool` (NumPy 1.20+ deprecation)
- `np.float` -> `float`
- Use `from numpy import object` if needed

---

## Unit 5: Train FNO on Burgers Equation

**Goal:** Successfully train the 1D FNO to convergence and record training metrics.

### 5.1 Configuration
The hyperparameters from the paper for Burgers (Table 1):
```python
modes = 16          # number of Fourier modes to keep
width = 64          # channel dimension of lifted representation
n_layers = 4        # number of Fourier layers
batch_size = 20
epochs = 500
learning_rate = 0.001
step_size = 100     # LR decay steps
gamma = 0.5         # LR decay factor
```

### 5.2 Run training
```bash
python fno_1d.py
```

Alternatively, create a minimal training script if the provided script is too entangled:

```python
# minimal_burgers_train.py
import torch
import numpy as np
from models.FNO1d import FNO1d
from utilities import LpLoss, BurgersLoader

# Hyperparameters
modes = 16
width = 64
n_layers = 4

# Load data
loader = BurgersLoader('data/burgers/burgers_data_R10.mat', batch_size=20, 
                        train_frac=1000/1200)

# Model
model = FNO1d(modes, width).cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)
loss_fn = LpLoss(size_average=True)

# Train
for epoch in range(500):
    model.train()
    for x, y in loader.train_loader:
        x, y = x.cuda(), y.cuda()
        optimizer.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
    scheduler.step()
    
    # Evaluate
    if epoch % 10 == 0:
        model.eval()
        test_err = 0
        with torch.no_grad():
            for x, y in loader.test_loader:
                x, y = x.cuda(), y.cuda()
                pred = model(x)
                test_err += loss_fn(pred, y).item()
        test_err /= len(loader.test_loader)
        print(f'Epoch {epoch}, Test L2 Error: {test_err:.6f}')

# Save model
torch.save(model.state_dict(), 'fno_burgers_trained.pt')
print(f'Final Test L2 Error: {test_err:.6f}')
```

### 5.3 Verification checkpoint
- Training loss should decrease steadily
- Test error should converge to around 0.004-0.008 after 500 epochs
- If test error is above 0.05, check:
  - Data normalization (input/output should be zero-mean unit-variance or similar)
  - Learning rate (try 0.0005 or 0.005)
  - Batch size (try larger batches: 50-100)

---

## Unit 6: Evaluate -- Table 1 (Burgers Relative L2 Error)

**Goal:** Compute the final relative L2 error on the test set and verify it matches the paper's Table 1.

### 6.1 Load trained model and evaluate

```python
# evaluate_table1.py
import torch
import numpy as np
from models.FNO1d import FNO1d
from utilities import LpLoss, BurgersLoader

# Load trained model
modes, width, n_layers = 16, 64, 4
model = FNO1d(modes, width)
model.load_state_dict(torch.load('fno_burgers_trained.pt'))
model.cuda()
model.eval()

# Load test data at s=8192 (the resolution used in Table 1)
loader = BurgersLoader('data/burgers/burgers_data_R10.mat', batch_size=20, 
                        resolution=8192)

# Compute relative L2 error
loss_fn = LpLoss(size_average=False)  # sum of losses
total_loss = 0.0
total_norm = 0.0

with torch.no_grad():
    for x, y in loader.test_loader:
        x, y = x.cuda(), y.cuda()
        pred = model(x)
        # Relative L2 = ||pred - y|| / ||y||
        err = torch.norm(pred - y, p=2) / torch.norm(y, p=2)
        total_loss += err.item()

avg_rel_l2 = total_loss / len(loader.test_loader)
print(f'Relative L2 Error (s=8192): {avg_rel_l2:.6f}')
print(f'Expected from paper: ~0.0049')
```

### 6.2 Tolerance for "match"
- Exact numerical match: unlikely (random seed, hardware differences)
- Reasonable range: 0.004 - 0.010
- The qualitative conclusion should match: FNO significantly outperforms NN, GNO, etc.

---

## Unit 7: Zero-Shot Super-Resolution -- Figure 3

**Goal:** Evaluate the model trained at s=256 on test data at resolutions s={256, 512, 1024, 2048, 4096, 8192} to demonstrate resolution invariance.

### 7.1 Generate Figure 3 data

```python
# figure3_burgers.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from models.FNO1d import FNO1d
from utilities import LpLoss
import scipy.io

# Load model trained at s=256
model = FNO1d(16, 64)
model.load_state_dict(torch.load('fno_burgers_trained.pt'))
model.cuda()
model.eval()

resolutions = [256, 512, 1024, 2048, 4096, 8192]
errors = []

for s in resolutions:
    # Load or downsample/interpolate test data to resolution s
    # (The FNO can handle this natively -- just feed in data at resolution s)
    test_x, test_y = load_burgers_test(resolution=s)  # n_samples x 1 x s
    
    avg_err = 0.0
    with torch.no_grad():
        for i in range(len(test_x)):
            x = test_x[i:i+1].cuda()
            y = test_y[i:i+1].cuda()
            pred = model(x)
            err = torch.norm(pred - y) / torch.norm(y)
            avg_err += err.item()
    avg_err /= len(test_x)
    errors.append(avg_err)
    print(f'Resolution {s}: Relative L2 Error = {avg_err:.6f}')

# Plot
plt.figure(figsize=(8, 5))
plt.semilogx(resolutions, errors, 'o-', linewidth=2, markersize=8, label='FNO')
plt.axhline(y=errors[0], color='gray', linestyle='--', alpha=0.5, label='Reference (s=256)')
plt.xlabel('Resolution (s)', fontsize=14)
plt.ylabel('Relative L2 Error', fontsize=14)
plt.title('Figure 3: Error vs. Resolution -- Burgers Equation', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figure3_burgers.png', dpi=150)
plt.show()

print('Results:')
for s, e in zip(resolutions, errors):
    print(f'  s={s:5d}: {e:.6f}')
```

### 7.2 Why Figure 3 demonstrates the key insight
If FNO is truly resolution-invariant:
- Error at s=512 should be nearly identical to s=256
- Error at s=8192 should be nearly identical to s=256
- Small deviations are expected due to numerical resolution of the ground truth

The paper's Figure 3 shows error essentially flat (or slightly decreasing) as resolution increases from 256 to 8192, while other operator learning methods (GNO, LNO, MGNO) show error degradation at higher resolutions because they are tied to a specific mesh.

### 7.3 Full Figure 3 reproduction (with baselines)
To fully reproduce Figure 3 with the comparison baselines:
```bash
# Run each baseline separately (or use a unified evaluation script)
python fno_1d.py      # FNO results
python gno_1d.py      # GNO results (if available)
python lno_1d.py      # LNO results (if available)
```

Then aggregate all results into one plot.

---

## Unit 8: Plot and Verify

**Goal:** Create publication-quality plots and verify the reproduced results.

### 8.1 Table 1 CSV output
```python
# Output as a formatted table
import pandas as pd
results = {
    'Model': ['FNO (reproduced)', 'FNO (paper)'],
    'Relative L2 Error': [avg_rel_l2, 0.0049],
    'Resolution': [8192, 8192],
}
df = pd.DataFrame(results)
print(df.to_markdown())
df.to_csv('table1_results.csv', index=False)
```

### 8.2 Qualitative check: plot sample predictions
```python
# Plot a few sample predictions vs ground truth
fig, axes = plt.subplots(3, 1, figsize=(10, 8))
for idx, ax in enumerate(axes):
    x = test_x[idx:idx+1].cuda()
    pred = model(x).cpu().squeeze().numpy()
    true = test_y[idx].cpu().squeeze().numpy()
    ax.plot(true, 'k-', label='Ground Truth', alpha=0.7)
    ax.plot(pred, 'r--', label='FNO Prediction', alpha=0.7)
    err = np.linalg.norm(pred - true) / np.linalg.norm(true)
    ax.set_title(f'Sample {idx+1}: Rel L2 Error = {err:.4f}')
    ax.legend()
plt.tight_layout()
plt.savefig('sample_predictions.png', dpi=150)
```

---

## Unit 9: Troubleshooting Guide

### Common Error #1: "module 'torch' has no attribute 'rfft'"
**Root cause:** PyTorch >= 1.7 deprecated `torch.rfft`.
**Fix:** Replace `torch.rfft(x, 1)` with `torch.fft.rfft(x, dim=-1)` throughout all model files.

### Common Error #2: "ValueError: could not broadcast input array"
**Root cause:** `.mat` file uses v7.3 format (HDF5) which `scipy.io.loadmat` cannot read.
**Fix:** Replace `scipy.io.loadmat` with `h5py.File` for that specific file.

### Common Error #3: "CUDA out of memory"
**Root cause:** Evaluating at s=8192 with full batch size.
**Fix:** Reduce batch size to 1-5 for high-resolution evaluation.

### Common Error #4: "ImportError: cannot import name 'FNO1d'"
**Root cause:** Running from wrong directory.
**Fix:** Run from repo root with `export PYTHONPATH=.:$PYTHONPATH` or use `python -m fourier_neural_operator.fno_1d`.

### Common Error #5: "tensorly not found"
**Root cause:** tensorly not installed (it's used in some utilities).
**Fix:** `pip install tensorly`. If it's only used in unused files, just install it.

### Common Error #6: Loss is NaN
**Root cause:** Learning rate too high, or data normalization missing.
**Fix:** Lower lr to 0.0005, check if data values are reasonable (not inf/nan).

---

## Summary: Reproduction Checklist

- [ ] Unit 1: Conda/pip environment created with Python 3.9 + PyTorch 1.13+
- [ ] Unit 1: All dependencies verified via import check
- [ ] Unit 2: Repository cloned and data files confirmed
- [ ] Unit 3: Codebase architecture understood; error log from first run captured
- [ ] Unit 4: FFT API migration applied (rfft/irfft refactor)
- [ ] Unit 4: h5py/scipy data loading fixed if needed
- [ ] Unit 4: All import errors resolved
- [ ] Unit 5: Training runs to completion (500 epochs)
- [ ] Unit 5: Training loss shows convergence
- [ ] Unit 6: Table 1 evaluation at s=8192 yields ~0.005 relative L2 error
- [ ] Unit 7: Figure 3 data collected for all 6 resolutions
- [ ] Unit 7: Error stays approximately flat across resolutions
- [ ] Unit 8: Plots generated, results documented
- [ ] Unit 8: Results compared to paper values with tolerance analysis
