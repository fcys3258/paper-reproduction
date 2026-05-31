"""
Unit 4: Position-wise Feed-Forward Network
============================================
Implements the feed-forward sublayer from Section 3.3 of the paper.

Equation:
    FFN(x) = ReLU(x @ W_1 + b_1) @ W_2 + b_2
           = max(0, xW_1 + b_1) W_2 + b_2

This is applied to each position separately and identically
(hence "position-wise"). Equivalent to two 1×1 convolutions.

Dimensions (base model):
    Input:  (B, S, d_model)   where d_model = 512
    Hidden: (B, S, d_ff)      where d_ff = 2048
    Output: (B, S, d_model)   where d_model = 512

Parameter count per layer:
    W_1: d_model × d_ff = 512 × 2048 = 1,048,576
    b_1: d_ff = 2,048
    W_2: d_ff × d_model = 2048 × 512 = 1,048,576
    b_2: d_model = 512
    Total: ~2.1M parameters per FFN layer

Why ReLU and not GELU or other activations?
    The paper was published in 2017, before GELU became popular.
    Modern re-implementations often use GELU/GeGLU (as in Llama, GPT-3+)
    because they perform slightly better, but for faithful reproduction
    we use ReLU.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionWiseFFN(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Two linear transformations with a ReLU activation in between:
        Linear (d_model → d_ff) → ReLU → Linear (d_ff → d_model)
    """

    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1):
        """
        Args:
            d_model: Input/output dimensionality
            d_ff: Inner (hidden) dimensionality
            dropout: Dropout probability
        """
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)  # W_1, b_1
        self.linear_2 = nn.Linear(d_ff, d_model)  # W_2, b_2
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization for linear layers."""
        nn.init.xavier_uniform_(self.linear_1.weight)
        nn.init.xavier_uniform_(self.linear_2.weight)
        nn.init.zeros_(self.linear_1.bias)
        nn.init.zeros_(self.linear_2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (batch_size, seq_len, d_model)

        Returns:
            output: (batch_size, seq_len, d_model)

        Note: nn.Linear applies the same transformation to each position
        independently — this is the "position-wise" property. The last
        dimension (d_model) is treated as the feature dimension.
        """
        # Step 1: Project to higher dimension and apply ReLU
        x = self.linear_1(x)  # (B, S, d_model) → (B, S, d_ff)
        x = F.relu(x)         # ReLU activation

        # Step 2: Dropout (per paper, after activation)
        x = self.dropout(x)

        # Step 3: Project back to d_model
        x = self.linear_2(x)  # (B, S, d_ff) → (B, S, d_model)

        return x


# ============================================================
# Verification Tests (Unit 4 verification criteria)
# ============================================================

def verify_position_wise_ffn():
    """Test the Position-wise FFN implementation."""
    print("=" * 60)
    print("Unit 4 Verification: Position-wise Feed-Forward Network")
    print("=" * 60)

    d_model, d_ff = 512, 2048
    ffn = PositionWiseFFN(d_model=d_model, d_ff=d_ff)

    # ---- Test 1: Parameter count ----
    params = sum(p.numel() for p in ffn.parameters())
    expected = (d_model * d_ff + d_ff) + (d_ff * d_model + d_model)
    assert params == expected, \
        f"Expected {expected} params, got {params}"
    print(f"  [PASS] Test 1: Parameter count = {params:,}")
    print(f"           W1: {d_model}×{d_ff}={d_model*d_ff:,}, "
          f"b1: {d_ff:,}, W2: {d_ff}×{d_model}={d_ff*d_model:,}, "
          f"b2: {d_model:,}")

    # ---- Test 2: Output shape ----
    batch_size, seq_len = 4, 20
    x = torch.randn(batch_size, seq_len, d_model)
    output = ffn(x)
    assert output.shape == (batch_size, seq_len, d_model), \
        f"Expected shape {(batch_size, seq_len, d_model)}, got {output.shape}"
    print(f"  [PASS] Test 2: Output shape = {output.shape}")

    # ---- Test 3: Position-wise property ----
    # Each position should be transformed independently.
    # Applying FFN to position i alone should give the same position-i
    # result as applying FFN to the full sequence.
    x_pos0 = x[:, 0:1, :]  # just position 0
    output_pos0_alone = ffn(x_pos0)
    output_full = ffn(x)
    assert torch.allclose(output_pos0_alone[0, 0], output_full[0, 0], atol=1e-5), \
        "Position-wise property violated: pos 0 alone ≠ pos 0 in full seq"
    print(f"  [PASS] Test 3: Position-wise property confirmed (independent per position)")

    # ---- Test 4: ReLU is applied ----
    # Test: negative inputs should produce zero or positive outputs
    # (but ReLU is inside, so we check that the transformation
    # is non-linear)
    x1 = torch.randn(batch_size, seq_len, d_model)
    x2 = torch.randn(batch_size, seq_len, d_model)
    out_sum = ffn(x1 + x2)
    out_separate = ffn(x1) + ffn(x2)
    assert not torch.allclose(out_sum, out_separate, atol=1e-5), \
        "FFN appears to be linear (ReLU might not be active)"
    print(f"  [PASS] Test 4: FFN is non-linear (ReLU is active)")

    # ---- Test 5: Gradient flow ----
    x_grad = x.clone().requires_grad_(True)
    out = ffn(x_grad)
    loss = out.sum()
    loss.backward()
    for name, param in ffn.named_parameters():
        assert param.grad is not None, f"Param '{name}' has no gradient"
        assert not torch.isnan(param.grad).any(), f"Param '{name}' has NaN grad"
    print(f"  [PASS] Test 5: Gradients flow through all parameters")

    # ---- Test 6: d_ff / d_model ratio ----
    ratio = d_ff / d_model
    print(f"  [INFO] d_ff/d_model = {ratio:.1f} (paper uses 4× expansion)")

    print("\n  All tests PASSED. Position-wise FFN is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_position_wise_ffn()
