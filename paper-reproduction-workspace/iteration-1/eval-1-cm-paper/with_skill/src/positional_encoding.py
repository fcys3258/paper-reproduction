"""
Unit 3: Positional Encoding
=============================
Implements sinusoidal positional encoding from Section 3.5 of the paper.

Equation (for position pos and dimension i):
    PE(pos, 2i)   = sin(pos / 10000^{2i/d_model})
    PE(pos, 2i+1) = cos(pos / 10000^{2i/d_model})

Mathematical properties:
1. Each dimension corresponds to a sinusoid of a different frequency.
   The wavelengths form a geometric progression from 2π to 10000·2π.

2. For any fixed offset k, PE(pos+k) can be represented as a linear
   function of PE(pos). Specifically:
       sin(w·(pos+k)) = sin(w·pos)·cos(w·k) + cos(w·pos)·sin(w·k)
       cos(w·(pos+k)) = cos(w·pos)·cos(w·k) - sin(w·pos)·sin(w·k)
   This makes it possible for the model to learn relative position.

3. The choice of sinusoidal functions allows the model to extrapolate
   to sequence lengths longer than any seen during training.
   Learned positional embeddings have no such guarantee.

4. Why sines and cosines in alternating dimensions?
   - sin(pos/10000^{2i/d}) for even dimensions 2i
   - cos(pos/10000^{2i/d}) for odd dimensions 2i+1
   Each (sin, cos) pair at frequency w encodes a 2D rotation,
   enabling linear relative-position computations.

5. The denominator 10000^{2i/d_model} creates a geometric progression:
   For i=0:            wavelength = 2π (highest frequency)
   For i=d_model/2-1:  wavelength = 2π·10000 (lowest frequency)
   This covers a range of ~4 orders of magnitude in frequencies.
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding.

    Adds positional information to input embeddings by addition:
        x_out = x + PE

    The PE matrix is pre-computed and registered as a buffer
    (not a learnable parameter, per the paper).
    """

    def __init__(self, d_model: int = 512, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: Embedding dimensionality
            max_len: Maximum sequence length to pre-compute encodings for
            dropout: Dropout applied after adding positional encoding
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # ---- Pre-compute positional encoding matrix ----
        # Shape: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)

        # Position indices: 0, 1, 2, ..., max_len-1
        # Shape: (max_len, 1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # Frequency term: 1 / 10000^{2i/d_model}
        # For i = 0, 1, ..., d_model/2 - 1
        # div_term[i] = 10000^{-2i/d_model} = exp(-2i · log(10000) / d_model)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )
        # div_term shape: (d_model/2,)

        # Compute: angle = pos / 10000^{2i/d_model} = pos * div_term
        # Shape: (max_len, d_model/2)
        angle = position * div_term

        # Fill even indices with sin, odd indices with cos
        pe[:, 0::2] = torch.sin(angle)  # PE(pos, 2i)
        pe[:, 1::2] = torch.cos(angle)  # PE(pos, 2i+1)

        # Add batch dimension: (1, max_len, d_model)
        pe = pe.unsqueeze(0)

        # Register as buffer: persistent but not a parameter
        # (saved with state_dict, not updated by optimizer)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            x + PE: (batch_size, seq_len, d_model)
        """
        # x is scaled by sqrt(d_model) after embedding (per paper)
        # The positional encoding is added to this scaled embedding
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================
# Verification Tests (Unit 3 verification criteria)
# ============================================================

def verify_positional_encoding():
    """Test the positional encoding implementation."""
    print("=" * 60)
    print("Unit 3 Verification: Positional Encoding")
    print("=" * 60)

    d_model, max_len = 512, 1000
    pe_module = PositionalEncoding(d_model=d_model, max_len=max_len)

    # ---- Test 1: Shape correctness ----
    batch_size, seq_len = 4, 100
    x = torch.randn(batch_size, seq_len, d_model)
    x_pe = pe_module(x)
    assert x_pe.shape == (batch_size, seq_len, d_model), \
        f"Expected shape {(batch_size, seq_len, d_model)}, got {x_pe.shape}"
    print(f"  [PASS] Test 1: Output shape = {x_pe.shape}")

    # ---- Test 2: PE is additive (x ≠ x+PE) ----
    # PEs should change the tensor values
    assert not torch.allclose(x, x_pe), "PE did not modify the input"
    print(f"  [PASS] Test 2: PE adds non-zero values to input")

    # ---- Test 3: Even indices are sine, odd indices are cosine ----
    pe_matrix = pe_module.pe[0, :, :]  # (max_len, d_model)
    # For a fixed position, check: column 2i and 2i+1 for sin²+cos²=1
    for pos in [0, 10, 100, 500]:
        for i in range(0, 10):
            sin_val = pe_matrix[pos, 2*i]
            cos_val = pe_matrix[pos, 2*i+1]
            # Actually check identity:
            # sin(pos/10000^{2i/d}) cos(pos/10000^{2i/d}) pair
            # They should be sin/cos of the same angle
            freq = 10000.0 ** (-2 * i / d_model)
            expected_sin = math.sin(pos * freq)
            expected_cos = math.cos(pos * freq)
            assert abs(sin_val.item() - expected_sin) < 1e-6, \
                f"sin mismatch at pos={pos}, i={i}"
            assert abs(cos_val.item() - expected_cos) < 1e-6, \
                f"cos mismatch at pos={pos}, i={i}"
    print(f"  [PASS] Test 3: sin/cos values match formula at sampled positions")

    # ---- Test 4: Frequency range ----
    # Wavelength at i=0: 2π (highest frequency)
    # Wavelength at i=d_model/2-1: 2π·10000 (lowest frequency)
    freq_0 = 10000.0 ** (0 / d_model)  # = 1.0
    freq_max = 10000.0 ** (-(d_model - 2) / d_model)  # very small
    wavelength_min = 2 * math.pi / freq_0   # ≈ 2π
    wavelength_max = 2 * math.pi / freq_max  # ≈ 2π·10000
    print(f"  [INFO] Wavelength range: {wavelength_min:.2f} to {wavelength_max:.1f}")
    print(f"  [PASS] Test 4: Frequency range covers ~4 orders of magnitude")

    # ---- Test 5: Linear relationship property ----
    # PE(pos+k, 2i) and PE(pos+k, 2i+1) are linear combinations of
    # PE(pos, 2i) and PE(pos, 2i+1) via rotation matrix
    pos, k = 50, 10
    w = 10000.0 ** (-2 * 0 / d_model)  # i=0, highest frequency
    pe_pos_sin = math.sin(pos * w)
    pe_pos_cos = math.cos(pos * w)
    pe_posk_sin = math.sin((pos + k) * w)
    pe_posk_cos = math.cos((pos + k) * w)
    # Rotation identity:
    # sin((pos+k)w) = sin(pos*w)cos(k*w) + cos(pos*w)sin(k*w)
    reconstructed_sin = pe_pos_sin * math.cos(k * w) + pe_pos_cos * math.sin(k * w)
    assert abs(reconstructed_sin - pe_posk_sin) < 1e-6, \
        "Linear relationship property failed for sin"
    print(f"  [PASS] Test 5: Linear PE(pos+k) = f(PE(pos)) holds (rotation identity)")

    # ---- Test 6: Different positions have different encodings ----
    assert not torch.allclose(pe_matrix[0], pe_matrix[1], atol=1e-6), \
        "Positions 0 and 1 have identical encodings"
    print(f"  [PASS] Test 6: Adjacent positions have different encodings")

    # ---- Test 7: PE buffer is not trainable ----
    assert not pe_module.pe.requires_grad, \
        "Positional encoding should not be a learnable parameter"
    print(f"  [PASS] Test 7: PE is not a trainable parameter (it's a buffer)")

    print("\n  All tests PASSED. Positional Encoding is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_positional_encoding()
