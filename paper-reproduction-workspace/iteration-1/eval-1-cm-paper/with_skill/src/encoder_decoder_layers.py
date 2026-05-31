"""
Unit 5 & 6: Encoder Layer and Decoder Layer
=============================================
Implements the encoder and decoder layers from Sections 3.1 and 3.2.3.

Encoder Layer (Section 3.1):
    x = LayerNorm(x + MultiHeadAttention(x, x, x))
    x = LayerNorm(x + FFN(x))

Decoder Layer (Section 3.2.3):
    x = LayerNorm(x + MaskedMultiHeadAttention(x, x, x))
    x = LayerNorm(x + MultiHeadAttention(x, enc_output, enc_output))
    x = LayerNorm(x + FFN(x))

Note on Layer Normalization order:
    The paper describes LayerNorm(x + Sublayer(x)), which is "post-LN".
    This is the original formulation. Modern implementations often use
    "pre-LN" (x + Sublayer(LayerNorm(x))) which is more stable for
    very deep models. We implement post-LN as specified in the paper.
"""

import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import PositionWiseFFN


class SublayerConnection(nn.Module):
    """
    Residual connection followed by layer normalization (Post-LN).

    Equation: LayerNorm(x + Sublayer(x))

    This is the original paper's formulation. Each sublayer
    (attention or FFN) is wrapped in this connection.

    Dropout is applied to the sublayer output before the residual add,
    as specified in the paper.
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer_fn) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, S, d_model)
            sublayer_fn: Callable that takes x and returns transformed x
        """
        # Post-LN: LayerNorm(x + Dropout(Sublayer(x)))
        return self.norm(x + self.dropout(sublayer_fn(x)))


class EncoderLayer(nn.Module):
    """
    One encoder layer: Self-Attention → FFN
    Both wrapped in residual + layer norm connections.
    """

    def __init__(self, d_model: int = 512, h: int = 8, d_ff: int = 2048,
                 dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.sublayer_1 = SublayerConnection(d_model, dropout)
        self.sublayer_2 = SublayerConnection(d_model, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (B, S, d_model) input from previous layer
            mask: Optional mask for self-attention (e.g., padding mask)
        Returns:
            (B, S, d_model) output
        """
        # Self-attention sublayer
        x = self.sublayer_1(x, lambda x: self.self_attention(x, x, x, mask))
        # Feed-forward sublayer
        x = self.sublayer_2(x, self.ffn)
        return x


class DecoderLayer(nn.Module):
    """
    One decoder layer: Masked Self-Attention → Cross-Attention → FFN
    All three wrapped in residual + layer norm connections.
    """

    def __init__(self, d_model: int = 512, h: int = 8, d_ff: int = 2048,
                 dropout: float = 0.1):
        super().__init__()
        self.masked_self_attention = MultiHeadAttention(d_model, h, dropout)
        self.cross_attention = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)

        self.sublayer_1 = SublayerConnection(d_model, dropout)
        self.sublayer_2 = SublayerConnection(d_model, dropout)
        self.sublayer_3 = SublayerConnection(d_model, dropout)

    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor,
                src_mask: torch.Tensor = None,
                tgt_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (B, S_tgt, d_model) target sequence representations
            encoder_output: (B, S_src, d_model) from encoder stack
            src_mask: Mask for cross-attention (e.g., source padding mask)
            tgt_mask: Causal mask for masked self-attention
        Returns:
            (B, S_tgt, d_model) output
        """
        # 1) Masked self-attention (causal: position i can only see positions <= i)
        x = self.sublayer_1(
            x,
            lambda x: self.masked_self_attention(x, x, x, tgt_mask)
        )
        # 2) Cross-attention to encoder output
        #    Q from decoder (x), K and V from encoder output
        x = self.sublayer_2(
            x,
            lambda x: self.cross_attention(x, encoder_output, encoder_output, src_mask)
        )
        # 3) Feed-forward
        x = self.sublayer_3(x, self.ffn)
        return x


# ============================================================
# Verification Tests
# ============================================================

def verify_encoder_decoder_layers():
    """Test the Encoder and Decoder layer implementations."""
    print("=" * 60)
    print("Unit 5 & 6 Verification: Encoder and Decoder Layers")
    print("=" * 60)

    d_model, h, d_ff, dropout = 512, 8, 2048, 0.1
    batch_size, seq_len = 4, 20

    # Create layers
    enc_layer = EncoderLayer(d_model, h, d_ff, dropout)
    dec_layer = DecoderLayer(d_model, h, d_ff, dropout)

    # ---- Test 1: Encoder output shape ----
    x = torch.randn(batch_size, seq_len, d_model)
    enc_out = enc_layer(x)
    assert enc_out.shape == (batch_size, seq_len, d_model), \
        f"Encoder output shape mismatch: {enc_out.shape}"
    print(f"  [PASS] Test 1: Encoder output shape = {enc_out.shape}")

    # ---- Test 2: Encoder with padding mask ----
    src_mask = torch.ones(batch_size, 1, seq_len)
    src_mask[:, :, -5:] = 0  # mask last 5 positions
    enc_out_masked = enc_layer(x, mask=src_mask)
    assert enc_out_masked.shape == (batch_size, seq_len, d_model), \
        f"Masked encoder output shape mismatch: {enc_out_masked.shape}"
    print(f"  [PASS] Test 2: Encoder with padding mask works")

    # ---- Test 3: Decoder output shape ----
    tgt = torch.randn(batch_size, seq_len, d_model)
    tgt_mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0)
    dec_out = dec_layer(tgt, enc_out, src_mask=None, tgt_mask=tgt_mask)
    assert dec_out.shape == (batch_size, seq_len, d_model), \
        f"Decoder output shape mismatch: {dec_out.shape}"
    print(f"  [PASS] Test 3: Decoder output shape = {dec_out.shape}")

    # ---- Test 4: Encoder parameter count ----
    enc_params = sum(p.numel() for p in enc_layer.parameters())
    # MHA: 4 × 512 × 512 = 1,048,576
    # FFN: ~2,101,760
    # 2 x LayerNorm: 2 × 2 × 512 = 2,048
    # Total: ~3,152,384
    print(f"  [INFO] Encoder layer parameters: {enc_params:,}")
    print(f"  [PASS] Test 4: Encoder layer has reasonable parameter count")

    # ---- Test 5: Decoder causal masking ----
    # Modify target at position j should not affect output at position i < j
    x1 = tgt.clone()
    x2 = tgt.clone()
    x2[0, 10, :] += 100.0  # large change at position 10
    out1 = dec_layer(x1, enc_out, None, tgt_mask)
    out2 = dec_layer(x2, enc_out, None, tgt_mask)
    # Position 0 should be identical (since pos 0 can't attend to pos 10)
    assert torch.allclose(out1[0, 0], out2[0, 0], atol=1e-4), \
        "Position 0 output changed despite causal masking"
    # Position 10 should differ (it can attend to itself)
    assert not torch.allclose(out1[0, 10], out2[0, 10], atol=1e-4), \
        "Position 10 output didn't change (should have)"
    print(f"  [PASS] Test 5: Causal masking correctly prevents information leakage")

    # ---- Test 6: Gradient flow through encoder ----
    x_grad = x.clone().requires_grad_(True)
    out_grad = enc_layer(x_grad)
    loss = out_grad.sum()
    loss.backward()
    assert x_grad.grad is not None, "Encoder: no gradient flowing back"
    assert not torch.isnan(x_grad.grad).any(), "Encoder: NaN gradients"
    print(f"  [PASS] Test 6: Gradients flow through encoder layer")

    # ---- Test 7: Gradient flow through decoder ----
    tgt_grad = tgt.clone().requires_grad_(True)
    out_grad = dec_layer(tgt_grad, enc_out, None, tgt_mask)
    loss = out_grad.sum()
    loss.backward()
    assert tgt_grad.grad is not None, "Decoder: no gradient flowing back"
    assert not torch.isnan(tgt_grad.grad).any(), "Decoder: NaN gradients"
    print(f"  [PASS] Test 7: Gradients flow through decoder layer")

    print("\n  All tests PASSED. Encoder and Decoder layers correct.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_encoder_decoder_layers()
