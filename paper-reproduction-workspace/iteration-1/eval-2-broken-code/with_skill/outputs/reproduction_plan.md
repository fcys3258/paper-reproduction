# Reproduction Plan: FNO Burgers Equation (Figure 3 + Table 1)

This plan breaks the reproduction into discrete, sequentially-dependent units, each producing a verifiable intermediate result.

---

## Overview of Reproducible Units

| Unit | Description | Dependency | Output | Status |
|------|-------------|-----------|--------|--------|
| 0 | Environment Setup & Diagnosis | None | Working Python env with all deps | -- |
| 1 | Validate Dataset Availability | Unit 0 | Confirmed .mat files, train/test splits | -- |
| 2 | Implement FNO-1D Core (single forward pass) | Unit 0 | Model runs forward pass without errors | -- |
| 3 | Training Loop + Sanity Check (100 epochs) | Units 0-2 | Loss curve decreasing, no NaN | -- |
| 4 | Full Training Run (500 epochs, N=1024) | Units 0-3 | Trained model checkpoint | -- |
| 5 | Reproduce Table 1 (N=1024 relative L2) | Unit 4 | Single number: ~0.005 | -- |
| 6 | Reproduce Figure 3 (multi-resolution test) | Unit 4 | Error vs resolution plot | -- |
| 7 | Validation & Wrap-Up | Units 5-6 | Comparison with paper numbers | -- |

---

## Unit 0: Environment Setup & Diagnosis

### Known Issues with the Official Code

The official FNO repository (`https://github.com/zongyi-li/fourier_neural_operator`) was written in 2020 and uses older PyTorch APIs. Common failure modes:

**Issue 1: `torch.fft` API changes** (PyTorch 1.7+)
- The official code uses `torch.rfft()` / `torch.irfft()` which were DEPRECATED in PyTorch 1.7 and REMOVED in PyTorch 1.9+.
- Fix: Replace with `torch.fft.rfft()` / `torch.fft.irfft()`.
- The new API returns complex tensors instead of two-channel real tensors -- requires reshaping logic changes.

**Issue 2: `torch.symeig` deprecation**
- Replaced by `torch.linalg.eigh` in PyTorch 1.9+

**Issue 3: Missing `tensorly` dependency**
- Install: `pip install tensorly`

**Issue 4: h5py / scipy.io for .mat files**
- Install: `pip install h5py scipy`

**Issue 5: CUDA version mismatch**
- The code relies on CUDA. If CUDA is not available, it should fall back to CPU (slow but functional for 1D problems).

### Action Plan for Unit 0

1. Read the official code's `requirements.txt` or `setup.py` if present
2. Create a fresh conda environment: `conda create -n fno python=3.10`
3. Install current PyTorch: `pip install torch torchvision`
4. Install other deps: `pip install numpy scipy matplotlib h5py tensorly`
5. Test import: `import torch; print(torch.__version__); import torch.fft`
6. If official code is available locally, attempt `python fourier_1d.py` and capture errors
7. Apply the FFT API fix by replacing the forward pass in the FNO layer
8. Verify CUDA availability or confirm CPU fallback works

### Checklist for Unit 0
- [ ] Python 3.8+ installed
- [ ] PyTorch installed with working FFT module
- [ ] All dependencies importable
- [ ] Dataset files located (train_IC.mat, test_IC.mat, etc.)
- [ ] A minimal script runs without ImportError or AttributeError

---

## Unit 1: Validate Dataset Availability

### Data Format

The Burgers dataset from the FNO repo is downloaded as:
- `burgers_data_R10.zip` → extracts to `burgers_data_R10/` directory
- Inside: `burgers_train.mat`, `burgers_test.mat` (or similar naming)

Alternative: The official repo README links to a Google Drive or the dataset can be generated from scratch using the spectral solver in `data_generation/burgers/`.

### Expected Contents

```python
import scipy.io as sio
data = sio.loadmat('burgers_train.mat')
# data['a']: input initial conditions (1000, 1024) or similar
# data['u']: output solutions (1000, 1024)
```

### Action Plan
1. Find the `.mat` files or download them
2. Load and inspect shapes: verify (N_samples, N_grid)
3. If files are missing, generate data using the solver in `data_generation/`
4. Write a small script: `check_data.py` that confirms shapes and plot a sample

---

## Unit 2: Implement FNO-1D Core

### Architecture Summary

```
SpectralConv1d:   input (batch, width, N) → FFT → truncate → matmul(R) → pad → IFFT → output (batch, width, N)
FNO1d:            input (batch, 1, N) → FC(1→width) → [SpectralConv1d + GELU] × 4 → FC(width→128) → FC(128→1)
```

### Detailed Pseudocode

```python
class SpectralConv1d(nn.Module):
    """1D Fourier layer: F^{-1}(R * F(x))"""
    def __init__(self, in_channels, out_channels, modes):
        # modes: number of low-frequency modes to keep
        # R: trainable complex weights of shape (in_channels, out_channels, modes)
        self.scale = 1.0 / (in_channels * out_channels)
        self.R = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat))

    def forward(self, x):
        # x: (batch, in_channels, N)
        batch = x.shape[0]
        # 1. RFFT along last dim
        x_ft = torch.fft.rfft(x)  # (batch, in_channels, N//2+1)
        # 2. Truncate to self.modes
        out_ft = torch.zeros(batch, self.out_channels, x.shape[-1]//2 + 1, dtype=torch.cfloat)
        # 3. Matrix multiplication: sum over input channels
        out_ft[:, :, :self.modes] = torch.einsum('bix,iox->box', x_ft[:, :, :self.modes], self.R)
        # 4. Inverse RFFT
        x_out = torch.fft.irfft(out_ft, n=x.shape[-1])  # (batch, out_channels, N)
        return x_out

class FNO1d(nn.Module):
    def __init__(self, modes, width=64):
        self.fc0 = nn.Linear(1, width)       # lifting
        self.conv0 = SpectralConv1d(width, width, modes)
        self.conv1 = SpectralConv1d(width, width, modes)
        self.conv2 = SpectralConv1d(width, width, modes)
        self.conv3 = SpectralConv1d(width, width, modes)
        self.w0 = nn.Conv1d(width, width, 1)  # local linear skip
        self.w1 = nn.Conv1d(width, width, 1)
        self.w2 = nn.Conv1d(width, width, 1)
        self.w3 = nn.Conv1d(width, width, 1)
        self.fc1 = nn.Linear(width, 128)       # projection
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        # x: (batch, N_grid), expand to (batch, 1, N_grid)
        x = x.unsqueeze(1)                     # (batch, 1, N)
        x = self.fc0(x).permute(0,2,1)         # (batch, width, N)

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)
        # ... repeat for conv1/2/3 ...

        x = x.permute(0,2,1)                   # (batch, N, width)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)                        # (batch, N, 1)
        return x.squeeze(-1)                   # (batch, N)
```

### Key Checks
- [ ] Input shape: (32, 1024) → output shape: (32, 1024)
- [ ] Gradient flows through `self.R` (complex parameters)
- [ ] FFT/IRFFT operations are on correct device

---

## Unit 3: Training Loop + Sanity Check (100 epochs)

### Training Setup

```python
# Hyperparameters
learning_rate = 0.001
batch_size = 20
epochs = 500           # we'll check at 100 for sanity
step_size = 100
gamma = 0.5
weight_decay = 1e-4

# Model
model = FNO1d(modes=16, width=64)
optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

# Loss
def LpLoss(y_pred, y_true, p=2):
    return torch.mean(torch.norm(y_pred - y_true, p=p, dim=-1) / torch.norm(y_true, p=p, dim=-1))
```

### Sanity Check Criteria

After 100 epochs on N=1024 training data:
- [ ] Training loss: should drop from ~0.5-1.0 to below ~0.05
- [ ] Test loss: should be below ~0.02
- [ ] No NaN or inf in any parameter
- [ ] Model parameters have reasonable magnitudes (not exploding)

---

## Unit 4: Full Training Run (500 epochs)

### Run Command

```bash
python train_fno_1d.py --modes 16 --width 64 --epochs 500 --batch_size 20 --lr 0.001
```

### Expected Results

- **Target:** Relative L2 error on N=1024 test set: ~0.004 - 0.006
- **Total runtime:** ~5-15 minutes on GPU, ~30-60 min on CPU
- **Model checkpoints:** Save every 100 epochs
- **Loss curve:** Log training and test loss per epoch → plot to verify smooth convergence

### Verification

- [ ] Final test loss consistently below 0.01
- [ ] Loss curve shows expected decay without spikes
- [ ] Model checkpoint saved successfully

---

## Unit 5: Reproduce Table 1 (N=1024 Relative L2 Error)

### What to Compute

Load the trained model and evaluate on the N=1024 test set:

```python
model.eval()
test_l2 = LpLoss(model(x_test), y_test)
print(f"FNO Relative L2 Error (N=1024): {test_l2:.6f}")
```

### Expected Result (from paper)

| Paper Reports | Our Target Range | Notes |
|--------------|-----------------|-------|
| ~0.0049 | 0.004 - 0.008 | Small variations from random seed, PyTorch version expected |

### Action
1. Run evaluation 3 times with different seeds → report mean ± std
2. Compare with paper: if within 0.003 of 0.0049, declare success
3. If discrepancy > 50%, check: training convergence, data loading, loss computation

---

## Unit 6: Reproduce Figure 3 (Multi-Resolution Test)

### What Figure 3 Shows

X-axis: Resolution N (log scale): 256, 512, 1024, 2048, 4096, 8192
Y-axis: Relative L2 Error (log scale)
Lines: FNO, CNN, FNO-2D, NN (pointwise MLP)

### Implementation

The key experiment: take the model trained ONLY on N=1024 and evaluate it at multiple resolutions:

```python
resolutions = [256, 512, 1024, 2048, 4096, 8192]
errors = []
for N in resolutions:
    x_test_N = interpolate_test_data(N)  # downsample test data to N grid points
    pred = model(x_test_N)               # FNO can handle any N!
    err = LpLoss(pred, y_test_N)
    errors.append(err)
```

### Critical Implementation Detail

Since FNO operates in the spatial domain with 1D convolutions, it naturally handles variable-length inputs. However:
- The `nn.Linear` layers in the lifting/projection are pointwise (1x1), so they work at any resolution
- The SpectralConv1d uses FFT which also works at any resolution
- The only constraint: the Fourier modes truncation must be <= N//2+1 for any resolution N

### Expected Plot Shape

```
Error
^
|  CNN  \___________  (decreases with resolution)
|
|  NN   -------------  (flat, high)
|
|  FNO-2D ------------  (flat, medium)
|
|  FNO  ______________  (flat, low)  <-- MESH INVARIANT!
+---------------------------> Resolution
   256   512  1024  2048  4096  8192
```

### Verification

- [ ] FNO error flat or very slightly decreasing across resolutions
- [ ] FNO error at N=8192 within 2x of error at N=256
- [ ] Overall error magnitude matches paper (~0.001-0.005)

---

## Unit 7: Validation & Wrap-Up

### Comparison Table

| Metric | Paper Value | Our Value | Match? | Notes |
|--------|------------|-----------|--------|-------|
| Table 1: FNO L2 error (N=1024) | 0.0049 | TBD | - | - |
| Table 1: FNO L2 error (N=2048) | 0.0043 | TBD | - | - |
| Figure 3: FNO @ N=256 | ~0.002 | TBD | - | - |
| Figure 3: FNO @ N=1024 | ~0.0015 | TBD | - | - |
| Figure 3: FNO @ N=8192 | ~0.002 | TBD | - | - |

### Acceptance Criteria

- Table 1 value within 20% of paper (or document the discrepancy)
- Figure 3 qualitatively matches: flat error curve for FNO
- Training and evaluation code is clean and reproducible

### Deliverables
- `fno_1d.py` — Core model definition
- `train_burgers.py` — Training script
- `eval_burgers.py` — Evaluation and Figure 3 generation
- `figure3.png` — Reproduced Figure 3
- `table1.txt` — Reproduced Table 1 results
- `README.md` — Reproduction instructions
