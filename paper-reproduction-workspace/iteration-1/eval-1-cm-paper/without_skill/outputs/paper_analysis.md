# Paper Analysis: Attention Is All You Need

**Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin
**Venue:** NeurIPS 2017
**arXiv:** 1706.03762

---

## 1. Problem Being Solved

### Core Problem
Sequence transduction tasks (e.g., machine translation) were dominated by recurrent neural networks (RNNs: LSTMs, GRUs) and convolutional neural networks (CNNs). RNNs process tokens sequentially, creating an inherent computational bottleneck that prevents parallelization across sequence positions. CNNs reduce sequential computation but struggle with long-range dependencies because the path length between positions grows with the number of layers.

### Proposed Solution
The **Transformer** -- the first transduction model relying entirely on **self-attention** (no recurrence, no convolution) to compute global dependencies between input and output tokens. This enables massively parallel training and yields state-of-the-art translation quality on WMT 2014 English-to-German (EN-DE) and English-to-French (EN-FR) datasets, with significantly less training time.

---

## 2. Method: Transformer Architecture

### 2.1 Overall Architecture

The model follows the standard encoder-decoder structure:

```
Encoder:  N=6 identical layers
  Each layer has two sub-layers:
    1. Multi-Head Self-Attention
    2. Position-wise Feed-Forward Network
  Each sub-layer wrapped with residual connection + LayerNorm: LayerNorm(x + Sublayer(x))

Decoder:  N=6 identical layers
  Each layer has three sub-layers:
    1. Masked Multi-Head Self-Attention (prevent attending to future positions)
    2. Cross-Attention (queries from decoder, keys/values from encoder)
    3. Position-wise Feed-Forward Network
  Residual + LayerNorm after each sub-layer
```

### 2.2 Scaled Dot-Product Attention (CORE EQUATION)

The attention function maps a query and a set of key-value pairs to an output.

```
Given: Queries Q (d_k dim), Keys K (d_k dim), Values V (d_v dim)

Attention(Q, K, V) = softmax( Q * K^T / sqrt(d_k) ) * V
```

**Step-by-step computation:**
1. Compute dot-product of Q with all K: `scores = Q @ K^T`  -- shape: (batch, heads, seq_q, seq_k)
2. Scale by sqrt(d_k) to prevent vanishing gradients from large dot products: `scores = scores / sqrt(d_k)`
3. Apply softmax to get attention weights: `weights = softmax(scores, dim=-1)`
4. Apply (optional) dropout to weights
5. Weighted sum over V: `output = weights @ V`

**Why scaling?** For large d_k, dot products grow large in magnitude, pushing softmax into regions with extremely small gradients. Scaling by 1/sqrt(d_k) counteracts this.

### 2.3 Multi-Head Attention

Instead of performing a single attention function with d_model-dimensional keys/queries/values, the model projects Q, K, V **h** times with different learned linear projections to d_k, d_k, d_v dimensions respectively.

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W^O

where head_i = Attention(Q @ W^Q_i,  K @ W^K_i,  V @ W^V_i)
```

**Shape conventions (base model):**
- d_model = 512
- h = 8 heads
- d_k = d_v = d_model / h = 64
- W^Q_i: (d_model, d_k) = (512, 64)
- W^K_i: (d_model, d_k) = (512, 64)
- W^V_i: (d_model, d_v) = (512, 64)
- W^O: (h * d_v, d_model) = (512, 512)

### 2.4 Position-wise Feed-Forward Network

```
FFN(x) = ReLU(x @ W1 + b1) @ W2 + b2
        = max(0, x @ W1 + b1) @ W2 + b2
```

- W1 shape: (d_model, d_ff) = (512, 2048)
- W2 shape: (d_ff, d_model) = (2048, 512)
- Applied independently to each position (same parameters across positions)

### 2.5 Positional Encoding

Since the model contains no recurrence or convolution, positional information must be injected:

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

where `pos` is the position and `i` is the dimension. Each dimension corresponds to a sinusoid of a different wavelength (2*pi to 20000*pi). The authors also experimented with learned positional embeddings with similar results.

### 2.6 Input/Output Embeddings

- Learned embeddings that map tokens to d_model-dimensional vectors: Embedding(vocab_size, d_model)
- Weight sharing: same weight matrix used for input embedding, output embedding, and pre-softmax linear transformation
- Scale embeddings by sqrt(d_model) before adding positional encoding

### 2.7 Output Probability

```
P_output = softmax(decoder_output @ W_embedding^T)
```

The final linear layer uses the transpose of the embedding matrix (weight tying).

---

## 3. Training Setup

### 3.1 Datasets

| Task | Dataset | Training Data |
|------|---------|--------------|
| EN-DE | WMT 2014 English-German | ~4.5M sentence pairs |
| EN-FR | WMT 2014 English-French | ~36M sentence pairs |

- Shared vocabulary using byte-pair encoding (BPE) with ~37K tokens for EN-DE
- Word-piece model with ~32K tokens for EN-FR (base model) and ~37K for big model

### 3.2 Hardware & Schedule

- **Hardware:** 8 NVIDIA P100 GPUs
- **Base model:** 100K steps, 12 hours (0.4s/step), ~65M parameters
- **Big model:** 300K steps, 3.5 days (1.0s/step), ~213M parameters

### 3.3 Optimizer: Adam with Custom LR Schedule

```
lrate = d_model^(-0.5) * min(step_num^(-0.5), step_num * warmup_steps^(-1.5))
```

This corresponds to:
- **Linear warmup** for the first `warmup_steps` (4000)
- **Inverse square root decay** after warmup

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| beta_1 | 0.9 |
| beta_2 | 0.98 |
| epsilon | 1e-9 |
| warmup_steps | 4000 |

### 3.4 Regularization

| Technique | Details |
|-----------|---------|
| **Dropout** | Applied to: (a) attention weights after softmax, (b) residual connections (output of each sub-layer before addition), (c) embedding + positional encoding sum |
| **Dropout rate** | P_drop = 0.1 (base model), varies for big model |
| **Label Smoothing** | epsilon_ls = 0.1 |
| **Gradient Clipping** | Clip global norm at 1.0 (not mentioned explicitly in this paper but common in implementations -- the paper only mentions using average of last 5 checkpoints for evaluation) |

### 3.5 Batching

- Sentence pairs batched by approximate sequence length
- Each training batch contains ~25,000 source tokens and ~25,000 target tokens
- Max sequence length: ~256 tokens (typical for base), can be higher for big model

---

## 4. Key Results: Table 2 (BLEU Scores)

The paper reports BLEU scores with **beam search** (beam size 4, length penalty alpha=0.6) and averaging the last 5 checkpoints (saved every 10 minutes).

### Table 2: Machine Translation BLEU Scores

| Model | EN-DE BLEU | EN-FR BLEU | Training Cost (FLOPs) |
|-------|-----------|-----------|----------------------|
| ByteNet | 23.75 | -- | -- |
| Deep-Att + PosUnk | -- | 39.2 | 1.0e20 |
| GNMT + RL | 24.6 | 39.92 | 2.3e19 |
| ConvS2S | 25.16 | 40.46 | 9.6e18 |
| MoE | 26.03 | 40.56 | 2.0e19 |
| Deep-Att + PosUnk Ensemble | -- | 40.4 | 8.0e20 |
| GNMT + RL Ensemble | 26.30 | 41.16 | 1.8e20 |
| ConvS2S Ensemble | 26.36 | **41.29** | 7.7e19 |
| **Transformer (base)** | **27.3** | 38.1 | 3.3e18 |
| **Transformer (big)** | **28.4** | **41.0** | 2.3e19 |
| Transformer (big) + ensemble (6 models) + checkpoint averaging | **28.4** | **41.8** | -- |

**Key observations:**
- The base Transformer surpasses all previous single models on EN-DE at a fraction of the training cost
- The big Transformer achieves state-of-the-art on EN-DE (28.4 BLEU) and is competitive on EN-FR (41.0 BLEU)
- The ensemble pushes EN-FR to 41.8, beating all prior ensemble methods
- Training cost is 1-2 orders of magnitude lower than competitive methods

---

## 5. Dependencies / Computational Requirements

### For Full Reproduction (Paper Scale)

| Resource | Requirement |
|----------|------------|
| **GPU** | 8 NVIDIA P100 (or equivalent, e.g., V100, A100, A10) |
| **GPU Memory** | ~16-24 GB per GPU |
| **Training Time (base)** | ~12 hours on 8 P100 GPUs |
| **Training Time (big)** | ~3.5 days on 8 P100 GPUs |
| **RAM** | ~64 GB+ |
| **Disk** | ~50 GB+ (for datasets) |

### For Educational / Reduced-Scale Reproduction

| Resource | Requirement |
|----------|------------|
| **GPU** | 1 NVIDIA GPU with 8-16 GB VRAM |
| **Training Time** | Several hours to days (depending on dataset size) |
| **Dataset** | WMT 2014 (or toy dataset like Multi30k, IWSLT) |

### Software Dependencies

- Python 3.7+
- PyTorch 1.8+ (or TensorFlow 2.x)
- `torchtext` (if using built-in datasets)
- `numpy`
- `sentencepiece` or `subword-nmt` (for BPE tokenization)
- `sacrebleu` (for BLEU evaluation)
- `tensorboard` or `wandb` (for loss tracking)

---

## 6. Mathematical Structure Summary

### Key Equations Summary

| Component | Equation | Shape Flow |
|-----------|----------|------------|
| **Embedding** | `emb = Embedding(x) * sqrt(d_model)` | (B, L) -> (B, L, d_model) |
| **Positional Encoding** | `x = emb + PE` | (B, L, d_model) |
| **Q/K/V Projection** | `Q = x @ W_Q; K = x @ W_K; V = x @ W_V` | (B, L, d_model) -> (B, h, L, d_k) |
| **Scaled Dot-Product Attention** | `Attn = softmax(QK^T / sqrt(d_k)) V` | (B, h, L, L) @ (B, h, L, d_v) -> (B, h, L, d_v) |
| **Multi-Head Concat** | `MH = concat(heads) @ W_O` | (B, L, h*d_v) @ (h*d_v, d_model) -> (B, L, d_model) |
| **Residual + Norm** | `out = LayerNorm(x + Dropout(Sublayer(x)))` | (B, L, d_model) |
| **FFN** | `FFN(x) = ReLU(x @ W1 + b1) @ W2 + b2` | (B, L, d_model) -> (B, L, d_ff) -> (B, L, d_model) |
| **Decoder Cross-Attention** | Q from decoder, K/V from encoder output | |
| **Output Probability** | `P = softmax(x @ W_emb^T)` | (B, L, d_model) @ (d_model, vocab) -> (B, L, vocab) |
| **Loss** | `CrossEntropyLoss(P, y_true)` with label smoothing | scalar |

### Key Design Decisions and Rationale

1. **No recurrence**: Enables parallel computation across all positions in the sequence. The self-attention layer connects all positions with O(1) sequential operations (vs O(n) for RNNs).

2. **Multi-head attention**: Allows the model to jointly attend to information from different representation subspaces at different positions. Without multi-head, the model averages gradient signals across all positions.

3. **Positional encoding as sinusoids**: Enables the model to extrapolate to sequence lengths longer than those seen during training. The deterministic nature also means no learnable parameters at startup.

4. **Layer normalization after residual (Post-LN)**: The original paper uses `LayerNorm(x + Sublayer(x))`. Later works (Pre-LN: `x + Sublayer(LayerNorm(x))`) showed better training stability, but the original ordering is what the paper evaluates.

5. **Label smoothing (0.1)**: Prevents the model from becoming overconfident, increases perplexity but improves BLEU.

6. **Weight tying (embedding/softmax)**: Reduces parameter count and acts as a natural regularizer.

---

## 7. Checklist Before Starting Reproduction

- [ ] Verify you can access the WMT 2014 dataset (or decide on a smaller alternative)
- [ ] Confirm GPU availability and memory constraints
- [ ] Plan to implement all sub-layers with numerical precision checks against known-good implementations
- [ ] Plan to log losses per step and per epoch for loss curve analysis
- [ ] Plan to compute BLEU with sacrebleu (signature: `BLEU+case.mixed+lang.en-de+numrefs.1+smooth.exp+test.wmt14+tok.13a+version.1.4.14`)
- [ ] Plan to implement checkpoint averaging (last 5 checkpoints) for final evaluation
