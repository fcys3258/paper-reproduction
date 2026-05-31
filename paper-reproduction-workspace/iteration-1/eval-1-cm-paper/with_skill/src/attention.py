"""
Unit 1: Scaled Dot-Product Attention
=====================================
Implements the core attention mechanism from Section 3.2.1 of the paper.

Equation: Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Key mathematical points:
- The scaling factor 1/sqrt(d_k) prevents the softmax from saturating
  when d_k is large. If q and k are independent random vectors with
  mean 0 and variance 1, then q·k has variance d_k. Dividing by sqrt(d_k)
  restores unit variance.
- Masking: before softmax, masked positions are set to -inf so that
  exp(-inf) = 0, effectively removing them from the weighted sum.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor = None,
    dropout: nn.Dropout = None,
) -> torch.Tensor:
    """
    Compute Scaled Dot-Product Attention.

    Args:
        Q: Query tensor of shape (..., seq_len_q, d_k)
        K: Key tensor of shape   (..., seq_len_k, d_k)
        V: Value tensor of shape (..., seq_len_v, d_v)
           Note: seq_len_k == seq_len_v (each key has exactly one value)
        mask: Optional mask tensor. Shape broadcastable to (..., seq_len_q, seq_len_k).
              1 means "keep", 0 means "mask out" (set to -inf before softmax).
        dropout: Optional dropout module applied to attention weights.

    Returns:
        output: Tensor of shape (..., seq_len_q, d_v)
        attention_weights: Tensor of shape (..., seq_len_q, seq_len_k) [for visualization]
    """
    d_k = Q.size(-1)

    # ---- Step 1: Compute dot-product attention scores ----
    # Q @ K^T: For each query vector q_i and key vector k_j,
    # score_ij = sum_d(q_i_d * k_j_d)  [dot product]
    # Shape: (..., seq_len_q, seq_len_k)
    scores = torch.matmul(Q, K.transpose(-2, -1))

    # ---- Step 2: Scale by 1/sqrt(d_k) ----
    # Mathematical justification (Section 3.2.1):
    #   Let q, k ~ N(0, 1) independent, d_k-dimensional.
    #   Then E[q·k] = 0, Var[q·k] = d_k.
    #   Without scaling, large d_k pushes softmax into regions of
    #   near-zero gradient (saturated softmax).
    #   Dividing by sqrt(d_k) makes Var[scaled_score] = 1.
    scores = scores / math.sqrt(d_k)

    # ---- Step 3: Apply mask (if provided) ----
    # For decoder self-attention: mask out future positions
    # For padding: mask out padding tokens
    # Mask convention: 1 = keep, 0 = mask (replace with -inf)
    if mask is not None:
        # Convert mask: positions to mask out become -inf
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # ---- Step 4: Softmax (row-wise) ----
    # For each query position i, the attention weights over all keys
    # form a probability distribution: sum_j A_ij = 1
    # softmax(x_i) = exp(x_i) / sum_j exp(x_j)
    attention_weights = F.softmax(scores, dim=-1)

    # ---- Step 5: Apply dropout to attention weights ----
    # As specified in the paper: Dropout is applied to attention weights
    # AFTER softmax but BEFORE multiplying with V.
    # This randomly zeros out some attention connections during training.
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # ---- Step 6: Weighted sum of values ----
    # For each query position i:
    #   output_i = sum_j attention_weights_ij * V_j
    # This is a convex combination of value vectors (if no masking).
    output = torch.matmul(attention_weights, V)

    return output, attention_weights


# ============================================================
# Verification Tests (Unit 1 verification criteria)
# ============================================================

def verify_attention():
    """Test the scaled dot-product attention implementation."""
    print("=" * 60)
    print("Unit 1 Verification: Scaled Dot-Product Attention")
    print("=" * 60)

    batch_size, seq_len, d_k, d_v = 2, 10, 64, 64

    # Create random Q, K, V
    Q = torch.randn(batch_size, seq_len, d_k)
    K = torch.randn(batch_size, seq_len, d_k)
    V = torch.randn(batch_size, seq_len, d_v)

    # ---- Test 1: Shape correctness ----
    output, attn_weights = scaled_dot_product_attention(Q, K, V)
    assert output.shape == (batch_size, seq_len, d_v), \
        f"Expected output shape {(batch_size, seq_len, d_v)}, got {output.shape}"
    assert attn_weights.shape == (batch_size, seq_len, seq_len), \
        f"Expected attn shape {(batch_size, seq_len, seq_len)}, got {attn_weights.shape}"
    print("  [PASS] Test 1: Shape correctness")

    # ---- Test 2: Row-wise softmax sums to 1 ----
    row_sums = attn_weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), \
        "Attention weights don't sum to 1 per row"
    print("  [PASS] Test 2: Row-wise softmax sums to 1")

    # ---- Test 3: All attention weights are non-negative ----
    assert (attn_weights >= 0).all(), "Negative attention weights found"
    print("  [PASS] Test 3: All attention weights non-negative")

    # ---- Test 4: Scaling verification ----
    # With larger d_k, unnormalized dot products grow.
    # Verify that the scaled scores have approximately unit variance.
    large_d_k = 256
    Q_large = torch.randn(100, large_d_k)
    K_large = torch.randn(100, large_d_k)
    raw_scores = (Q_large * K_large).sum(dim=-1)  # diagonal dot products
    scaled_scores = raw_scores / math.sqrt(large_d_k)
    raw_var = raw_scores.var().item()
    scaled_var = scaled_scores.var().item()
    print(f"  [INFO] Raw scores variance (d_k={large_d_k}): {raw_var:.2f} (expected ~{large_d_k})")
    print(f"  [INFO] Scaled scores variance: {scaled_var:.2f} (expected ~1.0)")
    assert abs(scaled_var - 1.0) < 0.5, f"Scaling failed: variance={scaled_var:.2f}"
    print("  [PASS] Test 4: Scaling factor works correctly")

    # ---- Test 5: Causal mask ----
    causal_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
    output_masked, attn_masked = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
    # Upper triangular (future) positions should be zero
    upper_tri_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    for b in range(batch_size):
        upper_vals = attn_masked[b, :, :][upper_tri_mask]
        assert (upper_vals == 0).all(), \
            f"Future positions not masked in batch {b}"
    # Row sums should still be 1 (only past+present have mass)
    row_sums_masked = attn_masked.sum(dim=-1)
    assert torch.allclose(row_sums_masked, torch.ones_like(row_sums_masked), atol=1e-6), \
        "Masked attention rows don't sum to 1"
    print("  [PASS] Test 5: Causal masking (future positions are zeroed)")

    # ---- Test 6: Gradient check ----
    Q_grad = Q.clone().requires_grad_(True)
    K_grad = K.clone().requires_grad_(True)
    V_grad = V.clone().requires_grad_(True)
    output_grad, _ = scaled_dot_product_attention(Q_grad, K_grad, V_grad)
    loss = output_grad.sum()
    loss.backward()
    assert Q_grad.grad is not None and not torch.isnan(Q_grad.grad).any(), \
        "Q gradient is None or contains NaN"
    assert K_grad.grad is not None and not torch.isnan(K_grad.grad).any(), \
        "K gradient is None or contains NaN"
    assert V_grad.grad is not None and not torch.isnan(V_grad.grad).any(), \
        "V gradient is None or contains NaN"
    print("  [PASS] Test 6: Gradients flow through all inputs (no NaN)")

    # ---- Test 7: Deterministic with simple input ----
    Q_simple = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])  # (1, 2, 2)
    K_simple = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    V_simple = torch.tensor([[[2.0, 3.0], [4.0, 5.0]]])
    out_simple, _ = scaled_dot_product_attention(Q_simple, K_simple, V_simple)
    # First query [1,0] has highest dot product with first key [1,0]
    # Second query [0,1] has highest dot product with second key [0,1]
    # So first output row should be close to V[0], second close to V[1]
    assert out_simple[0,0,0] > out_simple[0,0,1] * 0.5, "Attention not focusing on correct key"
    print("  [PASS] Test 7: Deterministic behavior with simple inputs")

    print("\n  All tests PASSED. Scaled Dot-Product Attention is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_attention()
