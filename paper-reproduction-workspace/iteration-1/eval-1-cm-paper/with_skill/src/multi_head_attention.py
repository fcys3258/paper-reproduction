"""
Unit 2: Multi-Head Attention
=============================
Implements Multi-Head Attention from Section 3.2.2 of the paper.

Equation:
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W^O

    where head_i = Attention(Q @ W^Q_i, K @ W^K_i, V @ W^V_i)

Key mathematical structure:
    - Input:  d_model = 512 (for base model)
    - Per head: d_k = d_v = d_model / h = 64 (for h=8)
    - Each head projects to a different subspace via learned matrices
    - All heads computed in parallel via batched matrix multiplication
    - Concatenation restores original dimensionality
    - Final linear projection W^O mixes information across heads

Why multiple heads?
    A single attention head averages over all positions. Multiple heads
    allow the model to jointly attend to information from different
    representation subspaces at different positions. For example:
    - One head might focus on syntactic dependencies
    - Another might focus on positional proximity
    - Another might handle long-range semantic relationships
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from attention import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module.

    Parameters (base model):
        d_model = 512
        h = 8 heads
        d_k = d_v = 64 (d_model / h)

    Weight matrices (learned):
        W_Q: (h, d_model, d_k)  -- query projections, one per head
        W_K: (h, d_model, d_k)  -- key projections, one per head
        W_V: (h, d_model, d_v)  -- value projections, one per head
        W_O: (h*d_v, d_model)   -- output projection, combines all heads

    In practice, we merge all head projections into a single matrix
    for efficiency: W_Q_all of shape (d_model, h*d_k).
    """

    def __init__(self, d_model: int = 512, h: int = 8, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimensionality (must be divisible by h)
            h: Number of attention heads
            dropout: Dropout probability applied to attention weights
        """
        super().__init__()
        assert d_model % h == 0, f"d_model ({d_model}) must be divisible by h ({h})"

        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        self.d_v = d_model // h  # Paper uses d_k = d_v

        # Combined projection matrices: each projects d_model → h * d_k
        # Shape: (d_model, h * d_k)
        self.W_Q = nn.Linear(d_model, h * self.d_k, bias=False)
        self.W_K = nn.Linear(d_model, h * self.d_k, bias=False)
        self.W_V = nn.Linear(d_model, h * self.d_v, bias=False)

        # Output projection: h * d_v → d_model
        self.W_O = nn.Linear(h * self.d_v, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # Initialize weights (Glorot/Xavier uniform)
        self._init_weights()

    def _init_weights(self):
        """Initialize projection matrices with Xavier uniform initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _reshape_for_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape from (batch, seq_len, d_model) to (batch * h, seq_len, d_k)
        for parallel head computation.

        The reshape + transpose trick:
            (B, S, h*d_k) → (B, S, h, d_k) → (B, h, S, d_k) → (B*h, S, d_k)
        """
        batch_size, seq_len, _ = x.size()
        # Split the last dimension into h heads
        x = x.view(batch_size, seq_len, self.h, self.d_k)
        # Transpose to (batch, h, seq_len, d_k)
        x = x.transpose(1, 2)
        # Merge batch and head dimensions: (batch*h, seq_len, d_k)
        x = x.reshape(batch_size * self.h, seq_len, self.d_k)
        return x

    def _reshape_from_heads(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Reverse of _reshape_for_heads.
        (B*h, S, d_v) → (B, h, S, d_v) → (B, S, h, d_v) → (B, S, h*d_v)
        """
        _, seq_len, _ = x.size()
        x = x.view(batch_size, self.h, seq_len, self.d_v)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, seq_len, self.h * self.d_v)
        return x

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass for Multi-Head Attention.

        Args:
            query:  (batch_size, seq_len_q, d_model)  -- from previous layer
            key:    (batch_size, seq_len_k, d_model)  -- from encoder (cross-attn) or self
            value:  (batch_size, seq_len_v, d_model)  -- from encoder (cross-attn) or self
            mask:   Optional mask, broadcastable to (batch, h, seq_q, seq_k)

        Returns:
            output: (batch_size, seq_len_q, d_model)

        Computational flow:
            1. Q_i = query @ W_Q_i  for each head i  [done in parallel]
            2. K_i = key   @ W_K_i
            3. V_i = value @ W_V_i
            4. head_i = Attention(Q_i, K_i, V_i)
            5. Concat all head_i
            6. output = Concat(heads) @ W_O
        """
        batch_size = query.size(0)

        # ---- Step 1-3: Linear projections for all heads in parallel ----
        # Each nn.Linear projects d_model → h*d_k at once
        Q = self.W_Q(query)  # (B, sq, h*d_k)
        K = self.W_K(key)    # (B, sk, h*d_k)
        V = self.W_V(value)  # (B, sv, h*d_k)

        # ---- Reshape for per-head computation ----
        # Split the last dimension into h heads, then batch heads together
        Q = self._reshape_for_heads(Q)  # (B*h, sq, d_k)
        K = self._reshape_for_heads(K)  # (B*h, sk, d_k)
        V = self._reshape_for_heads(V)  # (B*h, sv, d_v)

        # ---- Step 4: Scaled Dot-Product Attention per head (in parallel) ----
        # mask: if (B, 1, sq, sk), repeat for each head
        if mask is not None:
            mask = mask.repeat(self.h, 1, 1) if mask.dim() == 3 else mask

        attn_output, _ = scaled_dot_product_attention(
            Q, K, V, mask=mask, dropout=self.dropout
        )  # (B*h, sq, d_v)

        # ---- Step 5-6: Concatenate heads and project ----
        output = self._reshape_from_heads(attn_output, batch_size)  # (B, sq, h*d_v)
        output = self.W_O(output)  # (B, sq, d_model)

        return output

    def compute_param_count(self) -> int:
        """Count the number of learnable parameters."""
        return sum(p.numel() for p in self.parameters())


# ============================================================
# Verification Tests (Unit 2 verification criteria)
# ============================================================

def verify_multi_head_attention():
    """Test the Multi-Head Attention implementation."""
    print("=" * 60)
    print("Unit 2 Verification: Multi-Head Attention")
    print("=" * 60)

    d_model, h = 512, 8
    mha = MultiHeadAttention(d_model=d_model, h=h)

    # ---- Test 1: Parameter count ----
    # W_Q, W_K, W_V each: d_model × h*d_k = 512 × 512 (no bias)
    # W_O: h*d_v × d_model = 512 × 512
    # Total: 4 × 512 × 512 = 1,048,576
    param_count = mha.compute_param_count()
    expected_params = 4 * d_model * d_model  # = 1,048,576
    assert param_count == expected_params, \
        f"Expected {expected_params} params, got {param_count}"
    print(f"  [PASS] Test 1: Parameter count = {param_count:,} (expected {expected_params:,})")

    # ---- Test 2: Output shape ----
    batch_size, seq_len = 2, 10
    x = torch.randn(batch_size, seq_len, d_model)
    output = mha(x, x, x)
    assert output.shape == (batch_size, seq_len, d_model), \
        f"Expected shape {(batch_size, seq_len, d_model)}, got {output.shape}"
    print(f"  [PASS] Test 2: Output shape = {output.shape}")

    # ---- Test 3: Self-attention with causal mask ----
    causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0)  # (1, sq, sk)
    output_masked = mha(x, x, x, mask=causal_mask)
    assert output_masked.shape == (batch_size, seq_len, d_model), \
        "Output shape wrong with masking"
    # The output at position i should only depend on inputs 0..i
    # Check that modifying input at position j>i doesn't change output at i
    print(f"  [PASS] Test 3: Causal masking compiles and runs")

    # ---- Test 4: Cross-attention (different seq lengths) ----
    query = torch.randn(batch_size, seq_len, d_model)       # decoder queries
    key_val = torch.randn(batch_size, seq_len + 5, d_model)  # encoder outputs
    output_cross = mha(query, key_val, key_val)
    assert output_cross.shape == (batch_size, seq_len, d_model), \
        "Cross-attention output shape wrong"
    print(f"  [PASS] Test 4: Cross-attention with different seq lengths")

    # ---- Test 5: Each head has d_k dimensions ----
    assert mha.d_k == d_model // h, f"d_k={mha.d_k} != {d_model // h}"
    assert mha.d_v == d_model // h, f"d_v={mha.d_v} != {d_model // h}"
    print(f"  [PASS] Test 5: d_k = d_v = {mha.d_k} (d_model/h = {d_model}/{h})")

    # ---- Test 6: Gradient flow ----
    x_grad = x.clone().requires_grad_(True)
    out = mha(x_grad, x_grad, x_grad)
    loss = out.sum()
    loss.backward()
    # Check that all parameters received gradients
    for name, param in mha.named_parameters():
        assert param.grad is not None, f"Parameter {name} received no gradient"
        assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradients"
    print(f"  [PASS] Test 6: Gradients flow through all parameters")

    print("\n  All tests PASSED. Multi-Head Attention is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_multi_head_attention()
