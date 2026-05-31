---
name: paper-reproduction
description: >
  Use this skill whenever the user provides a paper PDF and wants to reproduce its experimental results,
  or mentions "reproduce paper", "replicate experiment", "implement this paper", "复现论文", "paper reproduction",
  "error decay plot", "reproduce figure", or similar phrases. This skill guides the user step-by-step through
  understanding the paper, finding or writing code, running experiments, and validating results against the paper.
  Also trigger when the user asks to implement a specific algorithm from a paper, validate a paper's claims,
  or generate figures/tables matching those in a published paper. Covers scientific computing, deep learning,
  computational mathematics, and related fields. Target audience is graduate students.
---

# Paper Reproduction

Guide the user through fully reproducing experimental results from a research paper, from PDF to validated output.

## Core Philosophy

Reproducing a paper is an iterative, detective-like process. Papers often omit details, use undocumented tricks, or contain errors. Your job is to help the user bridge the gap between what the paper says and what actually runs.

At each step, present your findings to the user and ask for confirmation before proceeding. Don't just execute — explain your reasoning so the user learns how to approach paper reproduction in general.

---

## Phase 1: Paper Understanding

### 1.1 Read the Paper

If the user provides a PDF, read it thoroughly. Extract and present:

- **Problem**: What problem does the paper solve? What's the setting?
- **Method**: What's the core algorithm or approach? List the key equations.
- **Experiments**: List every experiment, table, and figure the paper reports. For each:
  - What's being compared?
  - What metrics are used?
  - What datasets / test cases?
  - What parameters (grid size, learning rate, etc.)?
- **Dependencies**: What external libraries, datasets, or baselines does the paper reference?

Present this as a structured summary to the user. Ask: "Does this match your understanding? Anything I missed?"

### 1.2 Identify Reproducible Units

Break the paper into discrete, reproducible units. Each unit should produce one table, one figure, or one key numerical result. For example:

| Unit | Description | Output |
|------|-------------|--------|
| 1 | Implement the core algorithm | Working code |
| 2 | Reproduce Table 1 (convergence rates) | Table |
| 3 | Reproduce Figure 3 (error decay) | Plot |
| ... | ... | ... |

Number them clearly. This becomes the roadmap.

### 1.3 Extract Mathematical Details

For each equation or algorithm block in the paper, write it out in explicit, implementable form. Identify:

- What each symbol means concretely (dimensions, data types)
- Initialization / boundary conditions
- Stopping criteria
- Any hyperparameters and their values from the paper

If the paper says "we used Adam with learning rate 0.001" — capture that. If a parameter is missing, flag it as a gap to resolve later.

---

## Phase 2: Code Search

### 2.1 Search for Official Code

Search for the paper's official implementation:
- Check if the paper mentions a GitHub URL
- Search GitHub for the paper title, authors, or arXiv ID
- Check Papers With Code

If found, assess:
- Does it actually run? (Check for setup instructions, requirements files)
- Does it cover all the experiments the user wants?
- Is it well-documented enough to follow?

Present: "I found official code at [URL]. It covers experiments 1-3 but not 4-5. Shall we use it as a starting point, or implement from scratch?"

### 2.2 If No Code Exists

If no code is found, tell the user: "No official implementation found. We'll implement from scratch — this is normal, especially for older or niche papers." Then proceed to Phase 3.

### 2.3 Community Implementations

Optionally search for unofficial implementations. Flag quality concerns: "I found a community implementation but it has no tests and the last commit was 4 years ago. Use at your own risk."

---

## Phase 3: Environment Setup

### 3.1 Choose the Stack

Based on the paper's requirements, recommend a setup:
- **Language**: Python (default for ML/scientific computing), MATLAB, Julia, C++, etc.
- **Key libraries**: PyTorch/TensorFlow/JAX for DL, NumPy/SciPy for computational math, etc.
- **Environment**: conda, venv, or Docker

### 3.2 Create the Environment

Create the environment and install dependencies. Start with the paper's stated requirements, but be practical:
- Pin versions only where necessary
- Prefer current stable versions by default
- Note any version conflicts

### 3.3 Verify the Environment

Run a minimal sanity check: can we import the key libraries? Does CUDA work (if needed)? Report results to the user.

---

## Phase 4: Implementation

Work through the reproducible units one at a time, in dependency order.

### 4.1 Implement One Unit at a Time

For each unit:

1. **Plan**: Explain what this unit needs — inputs, algorithm steps, outputs
2. **Implement**: Write the code. Key principles:
   - Start simple and verify correctness before optimizing
   - Add assertions and sanity checks
   - Match the paper's notation in variable names where practical (makes debugging easier)
3. **Test**: Run a minimal test. Does it run without errors? Does the output look plausible?
4. **Review with user**: Show the output and ask: "Does this look right? Should we proceed to the next unit?"

### 4.2 Math → Code Translation Guide

When translating equations to code, follow these principles:

- **Preserve notation**: If the paper uses `\alpha`, use `alpha` (not `lr`), with a comment referencing the equation number
- **Vectorize carefully**: Papers describe element-wise operations mathematically; implement them vectorized in code
- **Watch for index conventions**: 0-indexed (code) vs 1-indexed (math) — translate explicitly
- **Check dimensions**: At every matrix multiplication or reshape, assert the expected shape
- **Numerical stability**: If the paper uses a naive formula that's numerically unstable, use the stable equivalent (e.g., log-sum-exp instead of softmax of logits)

### 4.3 Handling Missing Details

When the paper omits a detail needed for implementation:

1. Try reasonable defaults from the broader literature
2. If the paper's results can't be matched, systematically search the parameter space
3. Document every guess so the user knows what was assumed

Say: "The paper doesn't specify the batch size for this experiment. Common choices for this type of model are 32 or 64. I'll use 32 as a reasonable default. If results don't match, we can tune this."

---

## Phase 5: Running Experiments

### 5.1 Run Each Experiment

For each experiment from the roadmap:

1. State what specific command or script will run
2. Run it and capture the output
3. Note the runtime and resource usage
4. Flag any warnings or unexpected output

### 5.2 Generate Tables and Figures

Reproduce exactly what the paper shows:
- Match the visual style (line styles, colors, markers) as closely as practical
- Use the same axis labels, legends, and formatting
- For tables, match the column structure and reported precision (decimal places)

### 5.3 Report Intermediate Results

After each experiment completes, show the user what was produced and how it compares to the paper.

---

## Phase 6: Validation

### 6.1 Quantitative Comparison

For each reproduced result, compare with the paper:

- **Tables**: For each number, compute relative error. Flag any entry where |ours - paper| / |paper| > 5%
- **Figures**: Overlay your curve on the paper's (if the paper provides data) or visually compare side-by-side
- **Runtimes**: Note if your runtime differs significantly (different hardware is expected, but order-of-magnitude differences warrant investigation)

### 6.2 Present a Validation Summary

Create a summary table:

| Unit | Status | Match Level | Notes |
|------|--------|-------------|-------|
| Table 1 | ✓ | Within 1% | All entries match |
| Figure 2 | ✓ | Visual match | Same trend, slight offset in magnitude |
| Table 3 | ✗ | 15% off | Needs investigation |

### 6.3 Debug Discrepancies

For units that don't match:

1. Check for off-by-one errors (the most common cause)
2. Verify parameter values against the paper
3. Check initialization / random seeds
4. Look for implicit assumptions (e.g., data normalization, weight initialization)
5. Search for errata or author clarifications online

Involve the user: "Table 3 shows a 15% discrepancy. Possible causes: (a) the paper may have used a different normalization, (b) there could be a bug in the loss computation. Which would you like to investigate first?"

---

## Phase 7: Wrap-Up

### 7.1 Organize the Code

Once all experiments are reproduced:
- Structure the code cleanly (separate core algorithm, experiments, plotting)
- Add a README with reproduction instructions
- Note any deviations from the paper and why

### 7.2 Final Report

Present a final summary:
- What was successfully reproduced (with evidence)
- What couldn't be reproduced and why
- What assumptions were made
- Runtime and resource requirements
- Any insights gained during the process

---

## Important Defaults

- **Language**: Python unless the paper's domain strongly prefers something else (e.g., Julia for differential equations, MATLAB for control theory)
- **Framework**: PyTorch for deep learning, NumPy/SciPy for computational math
- **Plots**: matplotlib + seaborn for static plots, plotly for interactive
- **Environment**: conda/venv unless Docker is clearly needed
- **Version control**: Initialize a git repo at the start of each reproduction project

## Anti-Patterns to Avoid

- Don't try to implement everything at once and then debug a massive codebase — work incrementally, one unit at a time
- Don't silently fix discrepancies — always flag them to the user
- Don't assume missing details — explicitly state assumptions
- Don't optimize prematurely — get correct results first, then worry about speed
- Don't skip the validation phase — "runs without errors" is not the same as "reproduces the paper"
