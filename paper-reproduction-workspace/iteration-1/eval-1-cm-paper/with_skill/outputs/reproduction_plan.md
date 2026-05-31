# Reproduction Plan: Attention Is All You Need

## Roadmap of Reproducible Units

Each unit produces one verifiable result. Units are ordered by dependency. Checkpoint at each unit — verify output before proceeding.

---

### Unit 1: Scaled Dot-Product Attention (Standalone)

**Goal**: Implement and verify the core attention mechanism.

**Deliverable**: `attention.py` with `scaled_dot_product_attention(Q, K, V, mask=None)` function.

**Verification**:
- Shape correctness: given Q(2,10,64), K(2,10,64), V(2,10,64), output shape is (2,10,64)
- Scaling correctness: manually verify with known inputs that dividing by sqrt(d_k) is applied
- Mask correctness: apply causal mask, verify row-wise softmax sums to 1 and future positions have 0 weight
- Gradient check: verify gradients flow through all parameters (no NaN)

**Key equations implemented**:
```
Attention(Q,K,V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

---

### Unit 2: Multi-Head Attention

**Goal**: Implement multi-head attention wrapping scaled dot-product attention.

**Deliverable**: `multi_head_attention.py` with `MultiHeadAttention` class.

**Verification**:
- Parameter count check: d_model=512, h=8 → W_Q, W_K, W_V each 512×512, W_O 512×512 → 4×512×512 = 1,048,576 parameters (plus biases = 4×512)
- Output shape: input (B, S, 512) → output (B, S, 512)
- Each head processes d_k = d_v = 64 dimensional subspaces
- With causal mask: upper triangular part of attention matrix should be ~0

---

### Unit 3: Positional Encoding

**Goal**: Implement sinusoidal positional encoding.

**Deliverable**: `positional_encoding.py` with `PositionalEncoding` class.

**Verification**:
- Shape: PE(100, 512) shape is (1, 100, 512)
- Even indices (0,2,4,...) are sine, odd indices (1,3,5,...) are cosine
- Frequency at i=0: wavelength = 2π (high frequency)
- Frequency at i=255: wavelength = 10000·2π (low frequency)
- PE(pos+k) has a linear relationship with PE(pos) — verify by checking that cos(pos+k, 2i) can be expressed in terms of cos(pos, 2i) and sin(pos, 2i)

---

### Unit 4: Position-wise FFN

**Goal**: Implement the feed-forward sublayer.

**Deliverable**: `feed_forward.py` with `PositionWiseFFN` class.

**Verification**:
- Activation: ReLU between two linear layers
- d_ff=2048, d_model=512 → W1: 512×2048, W2: 2048×512
- Output shape: (B, S, 512) → (B, S, 2048) → (B, S, 512)
- Parameter count: 512×2048 + 2048 + 2048×512 + 512 = 2,101,760 = ~2.1M per layer

---

### Unit 5: Encoder Layer

**Goal**: Implement a single encoder layer (attention + FFN + residual + layer norm).

**Deliverable**: `encoder_layer.py` with `EncoderLayer` class.

**Verification**:
- Order: Self-Attention → Dropout → Add → LayerNorm → FFN → Dropout → Add → LayerNorm
- Shape: (B, S, d_model) → (B, S, d_model)
- At initialization: the residual connection should dominate (output ≈ input) since weights are small

---

### Unit 6: Decoder Layer

**Goal**: Implement a single decoder layer.

**Deliverable**: `decoder_layer.py` with `DecoderLayer` class.

**Verification**:
- Three sublayers: (1) Masked Self-Attention, (2) Cross-Attention to encoder output, (3) FFN
- Masked self-attention: position i can only attend to positions <= i
- Cross-attention: Q from decoder, K and V from encoder output
- Shape invariance preserved

---

### Unit 7: Full Transformer Model

**Goal**: Assemble encoder + decoder stacks into the complete Transformer.

**Deliverable**: `transformer.py` with `Transformer` class.

**Verification**:
- Parameter count: base model ~65M 
  - Embedding: vocab_size × d_model = 37000 × 512 ≈ 18.9M (shared input-output embedding)
  - Each encoder layer: ~7.1M (4.2M attention + 2.1M FFN + small LN params)
  - 6 encoder layers: ~42.5M
  - 6 decoder layers: ~7.1M × 6 = ~42.5M (plus cross-attention = ~2.1M extra per layer)
  - Total: ~65M (close to paper's reported ~65M)
- Forward pass compiles: (src, tgt) → logits
- Inference mode with greedy decoding works

---

### Unit 8: Learning Rate Schedule

**Goal**: Implement the warmup-decay schedule exactly.

**Deliverable**: `lr_schedule.py` with `NoamLRScheduler` or equivalent function.

**Verification**:
- Peak at step=4000: value = 512^{-0.5} * 4000^{-0.5} ≈ 0.000699
- At step=1: value ≈ 0.04419 * 1 * 4000^{-1.5} ≈ 1.11e-7 (very small, warmup)
- At step=100000: value ≈ 0.04419 * 100000^{-0.5} ≈ 1.40e-4 (decayed)
- Plot the schedule for 0-200000 steps, verify smoothness and correct asymptotics

---

### Unit 9: Label Smoothing Cross-Entropy

**Goal**: Implement label-smoothed cross entropy.

**Deliverable**: `label_smoothing.py`.

**Verification**:
- With ε=0.1, vocab_size=100: gold token gets 0.9 mass, remaining 99 tokens share 0.1 uniformly
- Loss for a perfect prediction (prob=1.0): not 0, but rather -log(0.9) ≈ 0.105
- Verify against PyTorch's `CrossEntropyLoss(label_smoothing=0.1)` for consistency

---

### Unit 10: Data Pipeline (Small Scale)

**Goal**: Set up a small-scale training dataset for rapid iteration.

**Deliverable**: `data.py`.

**Verification**:
- Synthetic copy task: generate random integer sequences, train Transformer to copy
- Or: Multi30k dataset (EN-DE, ~30K sentence pairs) for realistic translation at small scale
- Batching works: token-level batching with padding + masking
- Vocabulary creation from training data

---

### Unit 11: Training Loop

**Goal**: Implement the full training loop with the Adam optimizer and learning rate schedule.

**Deliverable**: `train.py`.

**Verification**:
- Loss decreases over first 1000 steps
- No NaN losses (attention scaling is working)
- Checkpoint save/load works
- Logging: step, loss, learning rate, perplexity, tokens/sec

---

### Unit 12: Loss Curve Generation (Reproduce Figure)

**Goal**: Train the model and produce training/validation loss curves.

**Deliverable**: Plot showing loss vs. steps, with the characteristic shape (steep initial drop, gradual convergence).

**Verification**:
- Validation loss roughly follows training loss (no significant divergence = no overfitting yet)
- Perplexity at convergence is reasonable for the dataset
- Loss curve smooth after initial warmup phase

---

### Unit 13: Translation and BLEU (Small Scale)

**Goal**: Generate translations and compute BLEU for small-scale training.

**Deliverable**: `translate.py` with beam search, BLEU computation script.

**Verification**:
- Beam search with beam_size=4 produces output
- BLEU score computed with sacrebleu
- Scores improve over training checkpoints

---

### Unit 14: Full-Scale Training (Aspirational)

**Goal**: Train on WMT EN-DE at full scale (if computational resources permit).

**Deliverable**: Results comparable to Table 2.

**Verification**:
- Base model EN-DE BLEU: ~27.3 (paper's reported score)
- Training time estimation and cost
- Tokenized BLEU matches paper's methodology

---

## Dependency Graph

```
Unit 1 (Attention)
  ├─→ Unit 2 (Multi-Head)
  │     ├─→ Unit 5 (Encoder Layer)
  │     │     └─→ Unit 7 (Full Transformer)
  │     │           ├─→ Unit 11 (Training Loop)
  │     │           │     └─→ Unit 12 (Loss Curve)
  │     │           └─→ Unit 13 (BLEU Evaluation)
  │     └─→ Unit 6 (Decoder Layer)
  │           └─→ Unit 7
  ├─→ Unit 3 (Positional Encoding) → Unit 7
  ├─→ Unit 4 (FFN) → Unit 5, Unit 6
  ├─→ Unit 8 (LR Schedule) → Unit 11
  ├─→ Unit 9 (Label Smoothing) → Unit 11
  └─→ Unit 10 (Data Pipeline) → Unit 11
```

## Recommended Approach for This Session

Given the user's interest in mathematical structure, we will:

1. **Focus deeply on Units 1-9** (mathematical core): implement each with detailed mathematical commentary
2. **Unit 10**: Use Multi30k dataset for feasible training
3. **Units 11-12**: Execute training and produce loss curves
4. **Unit 13**: Compute BLEU scores and compare with expectations
5. **Unit 14**: Only undertaken if the user has sufficient GPU resources (8×P100 equivalent or ~1×A100 with gradient accumulation)
