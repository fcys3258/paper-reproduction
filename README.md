# Paper Reproduction Skill

A Claude Code skill that guides users step-by-step through reproducing experimental results from research papers. Covers scientific computing, deep learning, and computational mathematics.

## What It Does

Given a paper (PDF or arXiv URL), this skill walks through a structured 7-phase workflow:

1. **Paper Understanding** — Read the paper, extract methods, equations, experiments
2. **Code Search** — Find official/community implementations, assess quality
3. **Environment Setup** — Create reproducible Python environments
4. **Implementation** — Translate math to code, one reproducible unit at a time
5. **Running Experiments** — Execute experiments, generate tables and figures
6. **Validation** — Quantitative comparison against reported results
7. **Wrap-Up** — Organize code, write README, document assumptions

## Key Features

- **Math → Code Translation**: Guidelines for preserving notation, handling index conventions, and numerical stability
- **Missing Details Protocol**: Systematic approach to filling gaps in paper descriptions
- **Validation Framework**: Relative error computation, visual comparison, discrepancy debugging
- **Beginner-Friendly**: Adapts guidance level based on user's stated experience
- **Anti-Pattern Prevention**: Explicitly avoids common mistakes (implement everything at once, skip validation, etc.)

## Installation

Copy the `paper-reproduction/` folder into your Claude Code skills directory, or install via plugin marketplace.

## Usage

Just ask Claude naturally:

```
"Help me reproduce Figure 3 and Table 1 from this paper: https://arxiv.org/abs/2010.08895"
"I need to replicate all experiments from the attached PDF"
"Walk me through implementing the attention mechanism from 'Attention Is All You Need'"
```

The skill triggers on phrases like "reproduce paper", "复现论文", "replicate experiment", "implement this paper", "error decay plot", and similar.

## Target Audience

Graduate students in computational math, scientific computing, deep learning, and related fields. Works for both first-time reproducers and experienced researchers.

## File Structure

```
paper-reproduction/
├── SKILL.md              # Main skill instructions
├── evals/
│   └── evals.json        # Test cases for evaluation
└── README.md
```

## Example

For the Fourier Neural Operator paper, the skill will:
1. Fetch the paper from arXiv and extract the core method (kernel integral in Fourier space)
2. Search for the official GitHub repo at `github.com/zongyi-li/fourier_neural_operator`
3. Diagnose common environment issues (e.g., `torch.rfft` API migration in PyTorch 1.9+)
4. Create a numbered roadmap: data pipeline → SpectralConv1d → training → Table 1 → Figure 3
5. Guide the user through implementing and validating each unit
6. Compare reproduced numbers against reported values (target: relative L2 error ≈ 0.0049)

## License

MIT
