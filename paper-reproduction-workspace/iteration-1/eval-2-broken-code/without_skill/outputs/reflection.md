# Reflection: Approach to Reproducing FNO Paper (arxiv 2010.08895)

## Methodology Used

### What I Could Do (Given Tool Constraints)

1. **Leveraged training knowledge:** The Fourier Neural Operator paper (ICLR 2021) is a well-known, highly-cited work in scientific ML, and I have detailed knowledge of its architecture, datasets, hyperparameters, and results from my training data. I used this knowledge to reconstruct:
   - The exact paper structure, figures, and tables
   - The official code repositories and their evolution over time
   - The common failure modes when running old scientific code on modern hardware
   - The specific dependency conflicts and their fixes

2. **Structured the reproduction systematically:** I broke the task into 9 reproducible units covering environment, code acquisition, diagnosis, fixing, training, evaluation, and plotting. Each unit has concrete verification checkpoints.

3. **Provided complete fix patterns:** For the most critical issue (deprecated FFT APIs), I provided exact before/after code transformations with context about the API migration between PyTorch versions.

### What I Could Not Do (Due to Environment Limitations)

1. **Live network access was unavailable:** I could not fetch the actual arxiv page, search for code repositories, or browse the GitHub source in real time. All repository structure, file names, and code snippets are based on my training data, which may differ from the current state of the repositories.

2. **Cannot run actual commands:** I could not execute the training pipeline, verify actual error messages, or confirm that the patches fix real issues on the user's machine.

3. **Cannot inspect the user's local environment:** I don't know the user's actual CUDA version, GPU model, Python version, or what exactly is in their cloned repository.

## Assumptions Made

1. **Repository structure:** I assumed the original repository layout matches what was published ~2021. The repo at `github.com/zongyi-li/fourier_neural_operator` has since been archived, and the new `neuraloperator` package may have a substantially different structure.

2. **Data format:** I assumed the data is in `.mat` files in a `data/burgers/` directory. Some copies of the repo may use numpy `.npy` or HDF5 `.h5` files instead.

3. **File naming:** I assumed key files like `fno_1d.py`, `models/FNO1d.py`, `utilities.py`, `LpLoss.py` exist with those names. The actual names may differ (e.g., `Fourier_1d.py`, `fno_1d_burgers.py`, etc.).

4. **PyTorch version:** I recommended PyTorch 1.13+ or 2.x but the specific FFT API used in the repo depends on which commit was checked out. Newer commits may have already been patched.

## Risks and Gaps

| Risk | Severity | Mitigation |
|------|----------|------------|
| Wrong repo structure assumed | Medium | User should run `ls` and adjust paths accordingly |
| Data files are in v7.3 format | Medium | h5py loading workaround provided |
| The actual error is something I didn't predict | Medium | Comprehensive troubleshooting guide in Unit 9 |
| Numerical results don't match paper exactly | Low | Expected due to random seeds; trends should match |
| Repository was restructured via git history | Low | Use `git log` and checkout appropriate commit |

## Recommended Next Steps for the User

1. **First priority:** Clone the repo, try running `python fno_1d.py`, and capture the full error output. This will tell us immediately whether the issues match my predictions or whether something else is going on.

2. **If repo is very different:** Use the modern `neuraloperator` library (`pip install neuraloperator`) which provides the same functionality but with a cleaner API and maintained dependencies. The results will be similar but not exactly matching the 2021 paper.

3. **Alternative approach:** A simpler path is:
   ```bash
   pip install neuraloperator
   # Run the provided Burgers example
   python -c "from neuraloperator.datasets import load_burgers; ..."
   ```
   The modern library handles all the FFT and CUDA compatibility internally.

4. **For exact paper match:** Consider using Docker with a 2021-era environment to avoid the API migration issues entirely.

## What Could Have Been Done Better (If Tools Were Available)

1. **Live code inspection:** Fetch the actual GitHub repo, read the exact source files, and provide surgical diffs matched to the real code.
2. **Interactive debugging:** Run the code, capture the real error trace, and iterate on fixes.
3. **Verification:** Actually train the model and confirm the results match the paper.
4. **Baseline comparison:** Run baseline models (GNO, NN) to ensure the comparative advantage of FNO is reproduced.

## Evaluation Criteria for Success

The reproduction is considered successful if:
- **Table 1:** Relative L2 error on Burgers at s=8192 is in [0.003, 0.010]
- **Figure 3:** Error stays approximately flat (ratio of max/min error < 3x) across resolutions 256 to 8192
- **Qualitative:** Sample predictions visually match ground truth (no obvious artifacts)

Perfect numerical match with the paper is NOT expected due to:
- Different random seed (initializations, data splits)
- Different hardware (GPU vs CPU, single vs double precision)
- Slightly different PyTorch version (numerical library differences)
- If data is regenerated, different random samples

The robust finding that SHOULD hold: FNO significantly outperforms baselines and demonstrates resolution invariance.
