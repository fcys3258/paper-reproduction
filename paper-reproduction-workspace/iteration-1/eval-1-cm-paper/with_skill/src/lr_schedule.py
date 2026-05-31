"""
Unit 8: Learning Rate Schedule (Noam Scheduler)
================================================
Implements the warmup-decay learning rate schedule from Section 5.3.

Equation:
    lrate = d_model^{-0.5} * min(step_num^{-0.5}, step_num * warmup_steps^{-1.5})

Mathematical analysis:
    The schedule has two phases:
    1. Warmup (steps < warmup_steps):
       lrate = d_model^{-0.5} * step * warmup_steps^{-1.5}
       - Linearly increases from 0
       - Second term (step * warmup_steps^{-1.5}) is smaller than step^{-0.5}

    2. Decay (steps >= warmup_steps):
       lrate = d_model^{-0.5} * step^{-0.5}
       - Inverse square root decay
       - This is the asymptotic behavior

    Peak at step = warmup_steps:
       lrate_peak = d_model^{-0.5} * warmup_steps^{-0.5}

    For the base model (d_model=512, warmup_steps=4000):
       lrate_peak = 512^{-0.5} * 4000^{-0.5}
                  = (1/22.627) * (1/63.246)
                  = 0.04419 * 0.01581
                  = 6.99e-4

    Derivative of the warmup phase:
       dlrate/dstep = d_model^{-0.5} * warmup_steps^{-1.5}
       = 512^{-0.5} * 4000^{-1.5}
       = 0.04419 * 3.953e-6
       = 1.747e-7
    So the slope is very gentle (~1.75e-7 per step).

Key insight: The warmup prevents the model from diverging early in
training. Without warmup, the initial gradients (with randomly
initialized weights) would produce parameter updates that are too
large for the residual connections to handle gracefully.
"""

import torch
import torch.optim as optim
import math
import numpy as np


class NoamLRScheduler:
    """
    Learning rate scheduler implementing the "Noam" schedule
    from Section 5.3 of the paper.

    This scheduler modifies the optimizer's learning rate at each step.
    Usage:
        scheduler = NoamLRScheduler(optimizer, d_model=512, warmup_steps=4000)
        for step in range(total_steps):
            scheduler.step()
            optimizer.step()
    """

    def __init__(self, optimizer: optim.Optimizer,
                 d_model: int = 512, warmup_steps: int = 4000,
                 factor: float = 1.0):
        """
        Args:
            optimizer: PyTorch optimizer (Adam)
            d_model: Model dimensionality
            warmup_steps: Number of warmup steps
            factor: Multiplicative scaling factor (1.0 = paper default)
        """
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        self._step = 0

    def step(self):
        """Update learning rate based on current step number."""
        self._step += 1
        lr = self.compute_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def compute_lr(self) -> float:
        """
        Compute learning rate for current step.

        Returns:
            lrate = factor * d_model^{-0.5} * min(step^{-0.5}, step * warmup^{-1.5})
        """
        step = self._step
        arg1 = step ** (-0.5)
        arg2 = step * (self.warmup_steps ** (-1.5))
        lr = self.factor * (self.d_model ** (-0.5)) * min(arg1, arg2)
        return lr

    def get_last_lr(self) -> float:
        """Get the current learning rate."""
        return self.compute_lr()

    def state_dict(self):
        """Serialize scheduler state for checkpointing."""
        return {
            'step': self._step,
            'd_model': self.d_model,
            'warmup_steps': self.warmup_steps,
            'factor': self.factor,
        }

    def load_state_dict(self, state_dict):
        """Load scheduler state from checkpoint."""
        self._step = state_dict['step']
        self.d_model = state_dict['d_model']
        self.warmup_steps = state_dict['warmup_steps']
        self.factor = state_dict.get('factor', 1.0)


def noam_lr_lambda(step: int, d_model: int = 512, warmup_steps: int = 4000,
                     factor: float = 1.0) -> float:
    """
    Lambda function for use with LambdaLR scheduler.

    Usage:
        scheduler = optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: noam_lr_lambda(step, d_model, warmup_steps)
        )
    """
    arg1 = step ** (-0.5)
    arg2 = step * (warmup_steps ** (-1.5))
    return factor * (d_model ** (-0.5)) * min(arg1, arg2)


# ============================================================
# Verification Tests
# ============================================================

def verify_lr_schedule():
    """Test the learning rate schedule implementation."""
    print("=" * 60)
    print("Unit 8 Verification: Learning Rate Schedule")
    print("=" * 60)

    d_model = 512
    warmup_steps = 4000

    # ---- Test 1: Peak learning rate ----
    # At step = warmup_steps, both parts of min() are equal
    peak_lr = noam_lr_lambda(warmup_steps, d_model, warmup_steps)
    expected_peak = (d_model ** (-0.5)) * (warmup_steps ** (-0.5))
    assert abs(peak_lr - expected_peak) < 1e-10, \
        f"Peak LR {peak_lr:.6e} != expected {expected_peak:.6e}"
    print(f"  [PASS] Test 1: Peak LR at step {warmup_steps}: {peak_lr:.6e}")
    print(f"           Expected: {expected_peak:.6e}")

    # ---- Test 2: Warmup phase ----
    # At step 1, should be very small
    lr_step1 = noam_lr_lambda(1, d_model, warmup_steps)
    assert lr_step1 < peak_lr, f"LR at step 1 ({lr_step1:.6e}) not < peak ({peak_lr:.6e})"
    print(f"  [PASS] Test 2: Warmup: LR(1) = {lr_step1:.6e} < LR(4000) = {peak_lr:.6e}")

    # ---- Test 3: Decay phase ----
    # At step 100000, should be much smaller than peak
    lr_100k = noam_lr_lambda(100000, d_model, warmup_steps)
    assert lr_100k < peak_lr, f"LR at step 100k ({lr_100k:.6e}) not < peak ({peak_lr:.6e})"
    print(f"  [PASS] Test 3: Decay: LR(100000) = {lr_100k:.6e}")

    # ---- Test 4: Asymptotic behavior ----
    # For large steps, lr ~ d_model^{-0.5} * step^{-0.5}
    step_large = 1000000
    lr_actual = noam_lr_lambda(step_large, d_model, warmup_steps)
    lr_expected = (d_model ** (-0.5)) * (step_large ** (-0.5))
    assert abs(lr_actual - lr_expected) < 1e-12, \
        f"Asymptotic: {lr_actual:.6e} != {lr_expected:.6e}"
    print(f"  [PASS] Test 4: Asymptotic: LR({step_large}) = {lr_actual:.6e}")
    print(f"           ≈ d_model^{-0.5} * step^{-0.5} = {lr_expected:.6e}")

    # ---- Test 5: Monotonic behavior ----
    # LR should increase during warmup, then decrease
    steps = [100, 500, 1000, 2000, 3000, 4000, 5000, 8000, 12000, 20000]
    lrs = [noam_lr_lambda(s, d_model, warmup_steps) for s in steps]
    # Should increase up to warmup_steps
    peak_idx = steps.index(warmup_steps)
    for i in range(peak_idx):
        assert lrs[i] <= lrs[i+1], f"Not increasing at {steps[i]}"
    # Should decrease after warmup_steps
    for i in range(peak_idx, len(lrs) - 1):
        assert lrs[i] >= lrs[i+1], f"Not decreasing at {steps[i]}"
    print(f"  [PASS] Test 5: Monotonic: increases during warmup, decreases after")

    # ---- Test 6: Schedule table ----
    print(f"  [INFO] Schedule table:")
    print(f"    {'Step':<10} {'LR':<15}")
    print(f"    {'-'*25}")
    for step in [1, 100, 500, 1000, 2000, 4000, 8000, 16000, 50000, 100000]:
        lr = noam_lr_lambda(step, d_model, warmup_steps)
        print(f"    {step:<10} {lr:.6e}")

    # ---- Test 7: Optimizer integration ----
    dummy_model = torch.nn.Linear(10, 10)
    optimizer = optim.Adam(dummy_model.parameters(), lr=0.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = NoamLRScheduler(optimizer, d_model, warmup_steps)

    scheduler.step()  # step 1
    lr_after_step1 = optimizer.param_groups[0]['lr']
    expected_lr1 = noam_lr_lambda(1, d_model, warmup_steps)
    assert abs(lr_after_step1 - expected_lr1) < 1e-15, \
        f"Optimizer LR {lr_after_step1:.6e} != expected {expected_lr1:.6e}"
    print(f"  [PASS] Test 7: Optimizer integration works")

    print("\n  All tests PASSED. Learning rate schedule is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_lr_schedule()
