# Reflection: How the Paper-Reproduction Skill Guided (or Failed to Guide) This Task

## 1. Overview

This reflection analyzes the application of the `paper-reproduction` skill to the user's request: reproducing Figure 3 and Table 1 from the Fourier Neural Operator paper (arXiv:2010.08895), given that the official code is broken with environment errors.

## 2. What the Skill Did Well

### Structured Phases

The skill's seven-phase structure provided a clear mental model for tackling the reproduction:

- **Phase 1 (Paper Understanding)** forced a thorough reading of the paper before touching any code. This proved essential because the FNO paper's core idea (Fourier-domain convolution) requires understanding the mathematical mapping from integral operators to FFT-based computation. Without this phase, one might waste time debugging code for an architecture they don't understand.

- **Phase 2 (Code Search)** correctly directed attention to the official repository (`github.com/zongyi-li/fourier_neural_operator`). The skill's guidance to assess "does it actually run?" and "does it cover the needed experiments?" is exactly right -- the user's problem is precisely that the official code does NOT run.

- **Phase 3 (Environment Setup)** provided a systematic approach to diagnosing the most common failure modes of scientific code: version mismatches, deprecated APIs, missing dependencies. The skill's instruction to "start with paper's stated requirements, but be practical" is crucial -- blindly installing from a 5-year-old `requirements.txt` will almost certainly fail.

- **Phase 4 (Implementation)** emphasized incremental development ("one unit at a time") and mathematical fidelity. The instruction to "preserve notation" and "check dimensions at every step" is especially important for the FNO, where complex-valued tensors in Fourier space can cause subtle bugs.

- **Phase 5 (Validation)** required quantitative comparison, not just "it runs." This prevents the common failure mode of producing results that are merely plausible without actually matching the paper.

### Concrete Guidance on Common Pitfalls

The skill correctly flags:
- Off-by-one errors (common in FFT truncation)
- Index conventions (0-indexed code vs 1-indexed math)
- Missing parameter values ("flag it as a gap to resolve later")
- Numerical stability concerns

### Anti-Patterns

The anti-patterns section ("don't implement everything at once", "don't silently fix discrepancies") are directly relevant. For a paper like FNO where the codebase has 10+ files with interdependencies, the instinct to fix everything at once is strong but wrong.

## 3. What the Skill Could Improve

### 3.1 Environment Diagnosis Needs More Specific Patterns

The skill says "diagnose common issues" but doesn't provide a taxonomy. For the FNO paper, the three most common failure modes are:

1. **FFT API migration** (PyTorch 1.7+ deprecated `torch.rfft` → `torch.fft.rfft`)
2. **Linear algebra deprecations** (`torch.symeig` → `torch.linalg.eigh`)
3. **Missing scientific computing deps** (tensorly, h5py)

A useful addition would be: "For PyTorch-based papers from 2018-2021, check: (a) is `torch.rfft` used? (b) is `torch.symeig` used? (c) is the code compatible with `torch.fft` module?"

### 3.2 Missing: "Dataset Acquisition" Phase

The FNO paper's Burgers experiment requires pre-generated `.mat` files that may not be easily accessible. The skill assumes the data comes with the code, but for many papers:
- Data links are dead (Google Drive, Dropbox)
- Data requires running a separate generation script that itself has dependencies
- Data format is undocumented

A "Phase 2.5: Data Acquisition" between Code Search and Environment Setup would be valuable.

### 3.3 Missing: "Debugging the Original Code vs Rewriting" Decision Framework

The user's code doesn't run. The skill doesn't provide clear criteria for when to:
- Debug and fix the official code line-by-line
- Use the official code as a reference and rewrite from scratch
- Abandon the official code entirely

For this paper, the answer is nuanced: the FNO core (SpectralConv) is ~30 lines and should be rewritten to use `torch.fft.rfft`, but the data loading and training script can be adapted from the official code with minor fixes.

### 3.4 Resolution-Specific Guidance for Operator Learning

The FNO paper's main claim (mesh invariance / zero-shot super-resolution) requires a specific experimental protocol that the skill doesn't address:

- The model is trained at ONE resolution (N=1024)
- Evaluation across MULTIPLE resolutions (256 through 8192)
- Interpolation is needed to generate test data at each resolution
- The model architecture must be resolution-agnostic (no hardcoded sizes)

This protocol is common to ALL neural operator papers (DeepONet, GNO, LNO, etc.) and deserves explicit treatment in a paper-reproduction skill.

## 4. Summary of How the Skill Helped

| Aspect | Rating | Notes |
|--------|--------|-------|
| Structure | ★★★★★ | The 7-phase structure is excellent and comprehensive |
| Mathematical guidance | ★★★★☆ | Good equation-to-code principles, could benefit from PDE-specific notes |
| Debugging guidance | ★★★☆☆ | Good general advice but missing version-specific common failures |
| Data handling | ★★☆☆☆ | Assumes data is available; needs a dedicated data phase |
| Operator-specific | ★★☆☆☆ | Doesn't address the unique aspects of operator learning (resolution invariance) |

## 5. What Was Actually Needed (For This Specific Paper)

The concrete, actionable steps to fix this user's problem are:

1. **Identify the FFT API issue**: Open `fourier_1d.py`, find `torch.rfft()` calls, replace with `torch.fft.rfft()` and adjust the complex number handling (remove the two-channel split, use actual complex tensors).

2. **Fix dependencies**: Install current PyTorch, tensorly, h5py, scipy.

3. **Get the data**: Download `burgers_data_R10.zip` from the official repo's release page, or run `data_generation/burgers/gen_burgers1.m` (MATLAB required) or its Python equivalent.

4. **Verify with a minimal forward pass**: Before full training, verify the model can process a (1, 1024) tensor.

5. **Train and validate**: Run 500 epochs, check loss convergence, evaluate at multiple resolutions.

The skill's phased structure provides the right framework for organizing these steps, but the specific technical fixes (FFT API change, complex tensor handling) require domain knowledge that the skill doesn't encode.

## 6. Conclusion

The `paper-reproduction` skill is fundamentally sound. It provides the right high-level structure and philosophical approach. However, for this specific evaluation task (broken scientific ML code from 2020), the skill would benefit from:

1. A concrete "common failures" catalog organized by framework and era
2. A dedicated data acquisition phase
3. Guidance on the fix-vs-rewrite decision
4. Domain-specific patterns for operator learning / PDE papers

The skill's greatest strength is preventing the user from diving into code prematurely. By mandating paper understanding first, it ensures the user knows WHAT the code should do before trying to fix WHY it doesn't. This alone makes it valuable compared to an unstructured debugging session.
