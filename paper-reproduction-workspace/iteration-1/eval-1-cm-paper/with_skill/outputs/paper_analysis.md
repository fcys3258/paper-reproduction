# Paper Analysis: Attention Is All You Need

**Paper**: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. "Attention Is All You Need." NeurIPS 2017.
**arXiv**: 1706.03762

---

## 1. Problem Statement

The paper addresses sequence transduction tasks (machine translation). Before this work, the dominant architectures were:
- **RNN/LSTM-based encoder-decoder** with attention (e.g., GNMT, Seq2Seq+Attention)
- **CNN-based** sequence models (e.g., ConvS2S)

**Core Problem**: RNNs process sequences sequentially (time step by time step), which:
1. Prevents parallelization across the sequence dimension
2. Creates a path length of O(n) between positions, making long-range dependency learning difficult
3. Suffers from vanishing/exploding gradient issues for very long sequences

The paper proposes the **Transformer**, a model that relies entirely on attention mechanisms, dispensing with recurrence and convolutions entirely.

## 2. Core Method: The Transformer Architecture

### 2.1 Overall Architecture (Encoder-Decoder)

```
Input Tokens → Input Embedding + Positional Encoding
     → Encoder × N (stacked)
         → Multi-Head Self-Attention
         → Add & Norm
         → Feed-Forward Network (position-wise)
         → Add & Norm
     → Decoder × N (stacked)
         → Masked Multi-Head Self-Attention
         → Add & Norm
         → Cross-Attention (attends to Encoder output)
         → Add & Norm
         → Feed-Forward Network
         → Add & Norm
     → Linear Projection + Softmax → Output Probabilities
```

### 2.2 Scaled Dot-Product Attention (Core Mechanism)

This is the fundamental building block. Given:
- **Q** (Query): matrix of dimension (..., seq_len_q, d_k)
- **K** (Key): matrix of dimension (..., seq_len_k, d_k)
- **V** (Value): matrix of dimension (..., seq_len_v, d_v) [note: seq_len_k = seq_len_v]

The attention function is:

```
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
```

**Step-by-step breakdown:**

1. **Compute attention scores**: S = Q @ K^T   → shape (..., seq_len_q, seq_len_k)
   - Each entry S_ij = dot product of query vector i and key vector j
   - Measures "how much should position i attend to position j"

2. **Scale**: S_scaled = S / sqrt(d_k)
   - **Why?** For large d_k, the dot product grows in magnitude proportionate to sqrt(d_k). This pushes the softmax into regions of extremely small gradients (saturated softmax)
   - Dividing by sqrt(d_k) keeps the variance of S_ij at 1, maintaining well-behaved gradients
   - Mathematical justification: If q, k are independent random vectors with mean 0 and variance 1, then E[q·k] = 0 and Var[q·k] = d_k

3. **Apply softmax row-wise**: A = softmax(S_scaled)   → shape (..., seq_len_q, seq_len_k)
   - For each query position i, A_i: = softmax(S_scaled_i:)
   - A_ij is the attention weight from query position i to key position j
   - Each row sums to 1: sum_j A_ij = 1

4. **Weighted sum of values**: Output = A @ V   → shape (..., seq_len_q, d_v)
   - Output_i = sum_j A_ij * V_j (convex combination of value vectors)

**Masking**: In the decoder self-attention, future positions are masked by setting attention scores to -inf before softmax, so that softmax(-inf) = 0.

### 2.3 Multi-Head Attention

Instead of one attention function with d_model-dimensional keys/queries/values:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W^O

where head_i = Attention(Q @ W^Q_i, K @ W^K_i, V @ W^V_i)
```

**Projection matrices:**
- W^Q_i ∈ R^{d_model × d_k}
- W^K_i ∈ R^{d_model × d_k}
- W^V_i ∈ R^{d_model × d_v}
- W^O ∈ R^{h·d_v × d_model}

**Paper Parameters (base model):**
- h = 8 heads
- d_model = 512
- d_k = d_v = d_model / h = 64

**Intuition**: Different heads learn to attend to different representation subspaces (syntactic, semantic, positional patterns).

**Computational complexity**: O(n^2·d) where n is sequence length. For self-attention, both Q and K are from the same source, so complexity is O(n^2·d_model) per layer.

### 2.4 Position-wise Feed-Forward Network (FFN)

```
FFN(x) = ReLU(x @ W_1 + b_1) @ W_2 + b_2
```

- Two linear transformations with ReLU in between
- Applied identically to each position separately (hence "position-wise")
- Inner dimension d_ff = 2048 (for base model)
- W_1 ∈ R^{d_model × d_ff}, W_2 ∈ R^{d_ff × d_model}

Equivalent to two 1×1 convolutions.

### 2.5 Positional Encoding

Since the Transformer has no recurrence or convolution, position information must be injected:

```
PE(pos, 2i)   = sin(pos / 10000^{2i/d_model})
PE(pos, 2i+1) = cos(pos / 10000^{2i/d_model})
```

- pos ∈ [0, seq_len-1]: position in the sequence
- i ∈ [0, d_model/2 - 1]: dimension index
- Wavelengths form a geometric progression from 2π to 10000·2π

**Why sinusoids?**
1. Allows the model to extrapolate to sequence lengths unseen during training
2. The linear relationship PE(pos+k) = f(PE(pos)) is theoretically learnable
3. Each dimension corresponds to a different frequency

### 2.6 Residual Connections and Layer Normalization

After each sublayer (attention or FFN):
```
Output = LayerNorm(x + Sublayer(x))
```

This is "Post-LN" (Layer Normalization applied after the residual add). Note: the original paper's description about the order is somewhat ambiguous, though the code implements post-LN.

### 2.7 Training Details

**Optimizer**: Adam with parameters:
- β_1 = 0.9, β_2 = 0.98, ε = 10^{-9}

**Learning Rate Schedule** (the famous "warmup then decay"):
```
lrate = d_model^{-0.5} * min(step_num^{-0.5}, step_num * warmup_steps^{-1.5})
```
- warmup_steps = 4000
- d_model = 512, so factor is 1/sqrt(512) ≈ 0.044

**Regularization**:
- Dropout: applied to attention weights, FFN outputs, and embedding sums
- P_drop = 0.1 for base model
- Label smoothing: ε_ls = 0.1

**Batch**:
- Each batch contains approximately 25,000 source tokens and 25,000 target tokens
- Sentences are bucketed by approximate length

**Training duration**:
- Base model: 100,000 steps on 8 NVIDIA P100 GPUs (~12 hours)
- Big model: 300,000 steps (~3.5 days)

### 2.8 Inference

- Beam search with beam size 4
- Length penalty: α = 0.6 for base, α = 0.6-1.0 range explored for big
- Maximum output length = input length + 50

---

## 3. Experiments

### 3.1 Machine Translation

- **Datasets**:
  - WMT 2014 English-German: ~4.5M sentence pairs
  - WMT 2014 English-French: ~36M sentence pairs
- **Tokenization**: Byte-Pair Encoding (BPE) with shared source-target vocabulary of ~37,000 tokens (for En-De); ~32,000 for En-Fr
- **Metric**: BLEU (case-sensitive)

### 3.2 Model Configurations

| Configuration | d_model | d_ff | h | d_k | d_v | P_drop | ε_ls | N (layers) | Params |
|---|---|---|---|---|---|---|---|---|---|
| Base | 512 | 2048 | 8 | 64 | 64 | 0.1 | 0.1 | 6 | 65M |
| Big | 1024 | 4096 | 16 | 64 | 64 | 0.3 | 0.1 | 6 | 213M |

### 3.3 Table 2: BLEU Scores (Machine Translation)

| Model | BLEU (EN-DE) | BLEU (EN-FR) | Training Cost (FLOPs) |
|---|---|---|---|
| ByteNet [18] | 23.75 | | |
| Deep-Att + PosUnk [39] | | 39.2 | 1.0·10^20 |
| GNMT + RL [38] | 24.6 | 39.92 | 2.3·10^19 |
| ConvS2S [9] | 25.16 | 40.46 | 9.6·10^18 |
| MoE [32] | 26.03 | 40.56 | 2.0·10^19 |
| Deep-Att + PosUnk Ensemble [39] | | 40.4 | 8.0·10^20 |
| GNMT + RL Ensemble [38] | 26.30 | 41.16 | 1.8·10^20 |
| ConvS2S Ensemble [9] | 26.36 | **41.29** | 7.7·10^19 |
| **Transformer (base, single)** | 27.3 | 38.1 | **3.3·10^18** |
| **Transformer (big, single)** | **28.4** | **41.0** | 2.3·10^19 |

**Key result**: The Transformer (big) achieved SOTA at the time (28.4 EN-DE, 41.0 EN-FR) with significantly less training cost.

### 3.4 Ablation Studies (Table 3)

Tested variations on EN-DE newstest2014:
- Number of heads (h=1, 4, 16, 32)
- Attention key size (d_k = 16, 32, 64, 128)
- Model size (d_model, d_ff)
- Dropout and label smoothing
- Positional encoding (learned vs sinusoidal)
- Attention type (dot-product vs additive)

### 3.5 English Constituency Parsing

The Transformer generalizes beyond translation. Trained on WSJ portion of Penn Treebank:
- ~40K training sentences
- Beam size 4 + 16 during inference
- Achieved 92.7 F1 (vs 91.3 prior SOTA) with semi-supervised training

---

## 4. Dependencies

### External Libraries and Tools
- **Deep learning framework**: TensorFlow (the original implementation used tensor2tensor library)
- **Tokenization**: Byte-Pair Encoding (BPE) via subword-nmt or SentencePiece
- **Evaluation**: multi-bleu.perl or sacrebleu
- **Datasets**: WMT 2014 EN-DE and EN-FR (requires downloading from statmt.org)

### Baseline Comparisons
- GNMT+RL (Wu et al., 2016)
- ConvS2S (Gehring et al., 2017)
- MoE (Shazeer et al., 2017)

---

## 5. Key Mathematical Details for Reproduction

### 5.1 Attention Gradient Flow

The attention computation's backward pass can be numerically sensitive. Key considerations:
- Use float32 (not float16) for attention weights
- The sqrt(d_k) scaling is critical for training stability
- Masking: set masked positions to large negative (-1e9) before softmax
- For very long sequences, consider memory-efficient attention variants (though the paper used standard attention with sequences ~100 tokens)

### 5.2 Initialization

- All weight matrices initialized with Xavier/Glorot uniform
- Biases initialized to 0
- Embeddings scaled by sqrt(d_model) after standard initialization (this is often missed in reproductions)

### 5.3 Label Smoothing Implementation

Cross-entropy loss with label smoothing ε_ls:
```
loss = -(1 - ε_ls) * log(p_true) - ε_ls/K * sum_k log(p_k)
```
where K = vocabulary size. This is equivalent to using a target distribution of (1-ε_ls) on the correct class and ε_ls/(K-1) uniformly on all other classes.

### 5.4 Learning Rate Schedule (Exact Formula)

In Python notation:
```python
def learning_rate(step, d_model=512, warmup_steps=4000):
    arg1 = step ** (-0.5)
    arg2 = step * (warmup_steps ** (-1.5))
    return (d_model ** (-0.5)) * min(arg1, arg2)
```

The peak learning rate (at step=warmup_steps=4000) is:
```
lrate_peak = d_model^{-0.5} * warmup_steps^{-0.5} = 512^{-0.5} * 4000^{-0.5} = 0.04419 * 0.01581 = 6.99e-4
```

---

## 6. Known Reproduction Pitfalls

1. **Post-LN vs Pre-LN**: The original paper used post-LN (LayerNorm(x + Sublayer(x))) which can be training-unstable. Many modern implementations use pre-LN (x + Sublayer(LayerNorm(x))) which is more stable.

2. **Weight tying**: Some implementations tie the decoder embedding and the final projection layer weights. The original paper may or may not have done this — the tensor2tensor implementation does share them.

3. **Dropout placement**: Dropout is applied to: (a) attention weights after softmax but before multiplying with V, (b) the output of each sublayer before the residual add, (c) the sum of embeddings + positional encodings.

4. **BPE implementation differences**: The exact BPE vocabulary size and merge operations affect downstream BLEU. The paper used 37K for EN-DE but different subword implementations produce slightly different tokenizations.

5. **Batch construction**: The paper uses token-level batching (not sentence-level), which is important for reproducible loss curves.

6. **Beam search hyperparameters**: Beam size (4), length penalty (α=0.6 for base), and max length formula (input_len + 50) all matter for BLEU.
