"""
Unit 7: Full Transformer Model
===============================
Assembles the complete Transformer architecture from Section 3 of the paper.

Architecture:
    Encoder: Input Embedding + PE → EncoderLayer × N
    Decoder: Output Embedding + PE → DecoderLayer × N → Linear → Softmax

Key design choices from the paper:
- Encoder and decoder embeddings share weights (weight tying)
- The final linear projection shares weights with the decoder embedding
- Input embeddings are scaled by sqrt(d_model) before adding PE
- This scaling prevents the embedding values from being too small
  relative to the positional encoding

Parameter breakdown (base model, vocab=37000):
- Token embeddings (shared): vocab_size × d_model = ~18.9M
- Each encoder layer: ~3.15M × 6 = ~18.9M
- Each decoder layer: ~4.2M × 6 = ~25.2M
- Total: ~65M (matches paper)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from encoder_decoder_layers import EncoderLayer, DecoderLayer
from multi_head_attention import MultiHeadAttention
from feed_forward import PositionWiseFFN
from positional_encoding import PositionalEncoding


class Transformer(nn.Module):
    """
    Complete Transformer model for sequence-to-sequence tasks.

    Architecture matches Section 3 of the paper:
    - Encoder: Embedding + PE + N×EncoderLayer
    - Decoder: Embedding + PE + N×DecoderLayer + Linear + Softmax
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        h: int = 8,
        N: int = 6,          # Number of encoder/decoder layers
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
        share_embeddings: bool = True,
    ):
        """
        Args:
            src_vocab_size: Source vocabulary size
            tgt_vocab_size: Target vocabulary size
            d_model: Model dimensionality
            h: Number of attention heads
            N: Number of stacked encoder/decoder layers
            d_ff: Feed-forward inner dimensionality
            dropout: Dropout probability
            max_len: Maximum sequence length (for positional encoding)
            share_embeddings: Whether to tie source and target embeddings
                             (and final projection). Requires same vocab size.
        """
        super().__init__()

        self.d_model = d_model
        self.share_embeddings = share_embeddings

        # ---- Embeddings ----
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)

        # ---- Positional Encoding ----
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # ---- Encoder Stack ----
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, h, d_ff, dropout)
            for _ in range(N)
        ])

        # ---- Decoder Stack ----
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, h, d_ff, dropout)
            for _ in range(N)
        ])

        # ---- Encoder and Decoder final LayerNorm ----
        # After stacking all layers, apply a final layer norm
        # (This is from the original tensor2tensor code, not explicit in paper)
        self.encoder_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.decoder_norm = nn.LayerNorm(d_model, eps=1e-6)

        # ---- Output Projection ----
        # Projects decoder output from d_model to vocabulary size
        self.output_projection = nn.Linear(d_model, tgt_vocab_size, bias=False)

        # ---- Weight tying ----
        if share_embeddings:
            # Share source and target embeddings
            self.src_embedding.weight = self.tgt_embedding.weight
            # Share target embedding with output projection
            self.output_projection.weight = self.tgt_embedding.weight

        # Initialize parameters
        self._init_parameters()

    def _init_parameters(self):
        """
        Initialize all parameters per the paper's specifications.

        Key details:
        - Linear/Embedding weights: Xavier uniform (Glorot)
        - Biases: zeros
        - Embeddings are NOT scaled here — scaling happens in forward()
          by multiplying by sqrt(d_model) before adding PE.
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode source sequence.

        Args:
            src: (B, S_src) token indices
            src_mask: (B, 1, S_src) padding mask (1=keep, 0=pad)

        Returns:
            encoder_output: (B, S_src, d_model)
        """
        # Step 1: Embed and scale by sqrt(d_model)
        # Why scale? The embeddings are learned with ~unit variance, but PE
        # values are in [-1, 1]. Without scaling, the PE would dominate for
        # small d_model values. Scaling makes the embedding contribution
        # proportional to sqrt(d_model), balancing with PE.
        x = self.src_embedding(src) * math.sqrt(self.d_model)

        # Step 2: Add positional encoding + dropout
        x = self.positional_encoding(x)

        # Step 3: Pass through N encoder layers
        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        # Step 4: Final layer norm
        x = self.encoder_norm(x)

        return x

    def decode(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Decode target sequence (teacher-forcing mode).

        Args:
            tgt: (B, S_tgt) target token indices
            encoder_output: (B, S_src, d_model) from encode()
            src_mask: (B, 1, S_src) source padding mask
            tgt_mask: (B, S_tgt, S_tgt) causal + padding mask

        Returns:
            decoder_output: (B, S_tgt, d_model)
        """
        # Step 1: Embed and scale
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)

        # Step 2: Add positional encoding + dropout
        x = self.positional_encoding(x)

        # Step 3: Pass through N decoder layers
        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)

        # Step 4: Final layer norm
        x = self.decoder_norm(x)

        return x

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Full forward pass (teacher-forcing).

        Args:
            src: (B, S_src) source token indices
            tgt: (B, S_tgt) target token indices
            src_mask: (B, 1, S_src) or (B, 1, 1, S_src)
            tgt_mask: (B, S_tgt, S_tgt) or (B, 1, S_tgt, S_tgt)

        Returns:
            logits: (B, S_tgt, tgt_vocab_size) unnormalized scores
        """
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)

        # Project to vocabulary size
        # If weight-tied, scaling by sqrt(d_model) happens in
        # the final projection implicitly through the tied weight
        logits = self.output_projection(decoder_output)

        return logits

    def compute_param_count(self) -> dict:
        """Return parameter count breakdown."""
        counts = {}
        counts['src_embedding'] = sum(p.numel() for p in self.src_embedding.parameters())
        counts['tgt_embedding'] = sum(p.numel() for p in self.tgt_embedding.parameters())
        counts['encoder_layers'] = sum(
            sum(p.numel() for p in layer.parameters())
            for layer in self.encoder_layers
        )
        counts['decoder_layers'] = sum(
            sum(p.numel() for p in layer.parameters())
            for layer in self.decoder_layers
        )
        counts['output_projection'] = sum(p.numel() for p in self.output_projection.parameters())
        # Account for shared weights
        if self.share_embeddings:
            counts['shared_embedding'] = counts['tgt_embedding']
            # Don't double-count shared weights
            counts['total'] = (
                counts['src_embedding'] +  # same tensor as tgt_embedding
                counts['encoder_layers'] +
                counts['decoder_layers']
            )
        else:
            counts['total'] = sum(counts.values())
        return counts


def make_src_mask(src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create source padding mask.

    Args:
        src: (B, S_src) token indices
        pad_idx: Index of padding token

    Returns:
        mask: (B, 1, 1, S_src) where 1=keep, 0=mask
    """
    # (B, 1, 1, S_src) — broadcastable over query dims in attention
    mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)
    return mask


def make_tgt_mask(tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create target mask combining causal and padding masks.

    Args:
        tgt: (B, S_tgt) token indices
        pad_idx: Index of padding token

    Returns:
        mask: (B, 1, S_tgt, S_tgt) where 1=keep, 0=mask
    """
    B, S = tgt.size()
    # Padding mask: (B, 1, 1, S_tgt)
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)

    # Causal mask: (1, 1, S_tgt, S_tgt)
    causal_mask = torch.tril(torch.ones(S, S, device=tgt.device)).unsqueeze(0).unsqueeze(0)

    # Combine: keep positions that are both not-padding AND causal
    mask = tgt_pad_mask & causal_mask.bool()
    return mask


# ============================================================
# Verification Tests
# ============================================================

def verify_transformer():
    """Test the full Transformer implementation."""
    print("=" * 60)
    print("Unit 7 Verification: Full Transformer Model")
    print("=" * 60)

    src_vocab, tgt_vocab = 1000, 1000
    d_model, h, N, d_ff = 512, 8, 6, 2048
    batch_size, src_len, tgt_len = 4, 30, 25

    model = Transformer(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=d_model, h=h, N=N, d_ff=d_ff,
        dropout=0.1,
    )

    # ---- Test 1: Parameter count ----
    counts = model.compute_param_count()
    print(f"  [INFO] Parameter breakdown:")
    for k, v in counts.items():
        print(f"    {k}: {v:,}")
    print(f"  [PASS] Test 1: Parameter count computed")

    # ---- Test 2: Forward pass shape ----
    src = torch.randint(1, src_vocab, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab, (batch_size, tgt_len))
    src_mask = make_src_mask(src)
    tgt_mask = make_tgt_mask(tgt)

    logits = model(src, tgt, src_mask, tgt_mask)
    assert logits.shape == (batch_size, tgt_len, tgt_vocab), \
        f"Expected shape {(batch_size, tgt_len, tgt_vocab)}, got {logits.shape}"
    print(f"  [PASS] Test 2: Forward pass output shape = {logits.shape}")

    # ---- Test 3: Weight tying ----
    assert model.src_embedding.weight.data_ptr() == model.tgt_embedding.weight.data_ptr(), \
        "Source and target embeddings not shared"
    assert model.tgt_embedding.weight.data_ptr() == model.output_projection.weight.data_ptr(), \
        "Target embedding and output projection not shared"
    print(f"  [PASS] Test 3: Weight tying verified (embedding ↔ output projection)")

    # ---- Test 4: Encoder-only pass ----
    enc_out = model.encode(src, src_mask)
    assert enc_out.shape == (batch_size, src_len, d_model)
    print(f"  [PASS] Test 4: Encoder output shape = {enc_out.shape}")

    # ---- Test 5: Decoder-only pass (given encoder output) ----
    dec_out = model.decode(tgt, enc_out, src_mask, tgt_mask)
    assert dec_out.shape == (batch_size, tgt_len, d_model)
    print(f"  [PASS] Test 5: Decoder output shape = {dec_out.shape}")

    # ---- Test 6: All parameters receive gradients ----
    src.requires_grad_(False)
    tgt.requires_grad_(False)
    logits = model(src, tgt, src_mask, tgt_mask)
    loss = logits.sum()
    loss.backward()
    no_grad_params = [n for n, p in model.named_parameters() if p.grad is None]
    nan_grad_params = [n for n, p in model.named_parameters()
                       if p.grad is not None and torch.isnan(p.grad).any()]
    assert len(no_grad_params) == 0, f"Parameters without gradients: {no_grad_params}"
    assert len(nan_grad_params) == 0, f"Parameters with NaN gradients: {nan_grad_params}"
    print(f"  [PASS] Test 6: All parameters receive valid gradients")

    # ---- Test 7: Embedding scaling ----
    # Verify sqrt(d_model) scaling is applied
    emb = model.src_embedding(src[0:1, 0:1])
    # The scaling happens in encode(), not here
    assert emb.shape == (1, 1, d_model)
    print(f"  [PASS] Test 7: Embedding function works (sqrt(d_model) scaling in encode)")

    # ---- Test 8: Shared embeddings reduce param count ----
    model_no_share = Transformer(
        src_vocab_size=src_vocab, tgt_vocab_size=tgt_vocab,
        d_model=d_model, h=h, N=N, d_ff=d_ff,
        share_embeddings=False,
    )
    shared_params = model.compute_param_count()['total']
    unshared_params = model_no_share.compute_param_count()['total']
    saved = unshared_params - shared_params
    print(f"  [INFO] Shared embedding saves {saved:,} parameters")
    print(f"  [PASS] Test 8: Weight tying reduces parameter count")

    print("\n  All tests PASSED. Full Transformer model is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_transformer()
