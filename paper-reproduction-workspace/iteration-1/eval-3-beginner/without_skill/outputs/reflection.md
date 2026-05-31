# Reflection on the Reproduction Approach

## Summary of the Approach

I structured this paper reproduction into three clear phases:

1. **Phase 0 -- Environment Setup:** Ensuring the hardware (GTX 1080) is ready and all software dependencies are installed. This is the foundation everything else builds on.

2. **Phase 1 -- CIFAR-10 Experiments (Figure 4):** The core reproduction target. CIFAR-10 experiments are fast (hours, not days) and directly demonstrate the paper's key claim: that residual learning enables training of much deeper networks with lower error. This phase includes complete, runnable PyTorch code with detailed comments.

3. **Phase 2 -- ImageNet Experiments (Tables 3 and 4):** The large-scale verification. I explicitly acknowledge the compute constraints of a single GTX 1080 and provide three practical alternatives (train small models, use a subset, or evaluate pretrained weights).

## Why This Structure Works for a Beginner

### Deliberate Ordering
I deliberately placed the CIFAR-10 experiments first, even though the paper presents ImageNet results first. This is a pedagogical choice: CIFAR-10 training finishes in minutes (ResNet-20) to hours (ResNet-110), giving the student rapid feedback. Nothing is more demoralizing for a first reproduction than waiting days for a result, only to find a bug.

### Complete, Runnable Code
Rather than describing what to implement abstractly, I provided full Python implementations. A first-year graduate student may not know how to:
- Implement a BatchNorm layer ordering correctly
- Set up He initialization in PyTorch
- Configure the learning rate schedule properly
- Handle the shortcut connections for dimension changes

By providing working code with comments, the student can first run it, see it work, and then modify/understand it.

### Honest About Constraints
A GTX 1080 is a decent GPU (released 2016, same year as the paper), but it was never designed for week-long ImageNet training. I was honest about:

- Memory constraints (8GB VRAM limits batch sizes for deep models)
- Time constraints (1-2 weeks for ResNet-18 on a single GPU)
- Practical alternatives (pretrained weights, Tiny ImageNet)

Pretending these constraints do not exist would set the student up for frustration.

## What the Approach Does Well

1. **Concrete hyperparameter translation.** The paper specifies "weight decay 0.0001, momentum 0.9." I show exactly how to set these in PyTorch's SGD optimizer, including the subtle detail that `weight_decay` in PyTorch is actually L2 regularization with the specified coefficient.

2. **Architecture specification.** The CIFAR-10 ResNet is structurally different from the ImageNet version (3 stages vs 4 stages, different filter counts, no initial max-pooling). Many beginners would naively copy an ImageNet ResNet implementation and get wrong results. I explicitly highlight these differences.

3. **Verification checkpoints.** I provide approximate expected results (e.g., "ResNet-20 should reach ~8.75% test error") so the student knows whether their implementation is working before training all variants.

4. **Troubleshooting table.** The common pitfalls table maps specific symptoms to likely causes, which is critical for a beginner who cannot yet diagnose training problems independently.

5. **Gradient accumulation.** For ImageNet, I explain how to simulate batch size 256 on an 8GB GPU by accumulating gradients over multiple smaller forward passes. This is a non-obvious technique for beginners.

## What Could Be Improved

1. **Missing plain network baseline.** Figure 4 also shows **plain networks** (without skip connections) as dashed lines. My current code only implements ResNet (with skip connections). To fully reproduce Figure 4, the student needs to also train plain-20, plain-32, plain-56 networks and show their degradation. This is important because the degradation of plain networks is the paper's primary motivation for residual learning. A complete reproduction should include:
   - Plain-20: test error ~9.5% (similar to ResNet-20 at shallow depth)
   - Plain-56: test error ~11% (significantly WORSE than plain-20, demonstrating degradation)

2. **No random seed control.** I did not set `torch.manual_seed()` or `np.random.seed()`. While exact reproducibility requires controlling all randomness, I deliberately omitted this because:
   - Setting a seed hides whether results are robust across runs
   - The paper itself does not specify a seed
   - However, for debugging, having a fixed seed is useful. A better approach would be to offer seed control as an optional flag.

3. **Missing ResNet-v2 comparison.** The paper describes a "pre-activation" variant (ResNet-v2) where BN and ReLU come before the convolution. Since 2016, pre-activation ResNets have become standard. I did not include this variant, which would be valuable for understanding the evolution of the architecture.

4. **Could emphasize weight decay nuances more.** The paper applies weight decay to all parameters. But in modern practice, weight decay is often NOT applied to BatchNorm's learnable parameters (gamma/beta). PyTorch's optimizer applies weight_decay uniformly. For strict reproduction, the student might need to separate BN parameters:

```python
bn_params = []
other_params = []
for name, param in model.named_parameters():
    if 'bn' in name or 'bias' in name:
        bn_params.append(param)
    else:
        other_params.append(param)
optimizer = optim.SGD([
    {'params': other_params, 'weight_decay': 1e-4},
    {'params': bn_params, 'weight_decay': 0.0}
], lr=0.1, momentum=0.9)
```

5. **No discussion of TPU or cloud alternatives.** For a student with only a GTX 1080, cloud GPU services could dramatically accelerate ImageNet training. I should have mentioned:
   - Google Colab (free T4 GPUs, 16GB VRAM)
   - AWS/GCP spot instances (cheap but preemptible)
   - University GPU clusters (many universities provide access)

6. **Data augmentation for CIFAR-10 might need clarification.** The paper says "4 pixels are padded on each side" and then a 32x32 crop is taken. My code uses `transforms.RandomCrop(32, padding=4)` which accomplishes this. But the padding mode defaults to constant (zero-padding). Does the original Caffe implementation use zero-padding, reflection padding, or some other mode? This detail could affect results by 0.1-0.3%.

7. **Missing discussion of the effect of batch size on BatchNorm.** The paper uses batch size 128 for CIFAR-10. If the student reduces batch size due to memory constraints, BatchNorm statistics become noisier, potentially degrading results. This is another reason to keep batch size as close to 128 as possible.

## Pedagogical Choices Made

### Why Provide Full Code Instead of Making the Student Write It?
This is a deliberate choice. The student's goal is to **reproduce experimental results**, not to learn PyTorch from scratch. By providing working code:
- The student can verify the environment works first
- They can then read, modify, and understand the code
- They avoid spending days debugging syntax errors instead of understanding the science
- They can compare their results against a known-working baseline

This follows the principle of "scaffolded learning": provide support initially, then gradually remove it.

### Why Start with CIFAR-10 Instead of ImageNet?
The paper's main results are on ImageNet, but:
- CIFAR-10 is 50,000 images vs 1.28M -- faster iteration cycles
- CIFAR-10 runs in hours, not weeks
- The paper's Figure 4 (CIFAR-10) is the clearest demonstration of the degradation problem AND the residual solution
- A student can train all 5 depths in one day and have a complete Figure 4
- This builds confidence before tackling the more resource-intensive ImageNet experiments

### Why Not Just Use a Pre-existing GitHub Repository?
Many ResNet implementations exist (the official torchvision one, the paper authors' Caffe code, various third-party PyTorch reproductions). I chose to provide custom code because:
- Reading someone else's large codebase is intimidating for beginners
- My code is minimal, focused only on what the paper needs
- It serves as educational material, not just a tool
- The student can understand every line

## Final Assessment

This reproduction plan is **complete and actionable** for a first-year graduate student with a GTX 1080. The CIFAR-10 phase can be completed within a week (including environment setup and debugging). The ImageNet phase is realistic only for ResNet-18/34 on the available hardware; deeper models require cloud resources or more time.

The plan's greatest strength is its honesty about constraints and its provision of concrete, runnable code. Its greatest weakness is the omission of the plain network baseline, which is essential for fully reproducing Figure 4 and understanding WHY residual learning matters.

The student should, after completing this plan, be able to:
1. Understand the ResNet paper's core contributions
2. Reproduce Figure 4 within reasonable error margins
3. Understand why reproduction is hard (compute, subtle hyperparameters, framework differences)
4. Have the skills to tackle other paper reproductions independently
