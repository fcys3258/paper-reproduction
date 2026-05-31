# Reproduction Plan: Attention Is All You Need (Transformer)

This is a **numbered, step-by-step roadmap** to reproduce the core contributions of the paper. Each step is designed to be independently verifiable. The plan is organized into phases -- start from the innermost building blocks and work outward.

---

## Phase 0: Environment Setup & Data Preparation

### Step 0.1: Set up the Python environment
```bash
conda create -n transformer python=3.9
conda activate transformer
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy matplotlib tensorboard sacrebleu sentencepiece tokenizers
```

**Verification:** `python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"` returns True and a version string.

### Step 0.2: Decide on dataset scale
Choose one of three scales:

| Scale | Dataset | Pairs | GPU Need | Purpose |
|-------|---------|-------|----------|---------|
| **Minimal** | Multi30k (en-de) | ~30K | 1 GPU, 4GB | Quick functional check, verify shapes, loss decreases |
| **Medium** | IWSLT 2016 (en-de) | ~200K | 1 GPU, 8-16GB | Get reasonable BLEU, see full convergence |
| **Full** | WMT 2014 (en-de) | ~4.5M | 4-8 GPUs | Match paper's Table 2 BLEU |

**Recommendation for computational mathematics focus:** Start with **Medium (IWSLT 2016)**. It is small enough for a single GPU but large enough to show meaningful BLEU scores and loss curve behavior.

### Step 0.3: Download and tokenize the dataset
Download from `torchtext.datasets` or via direct download. Train a BPE tokenizer:
```python
from tokenizers import ByteLevelBPETokenizer
tokenizer = ByteLevelBPETokenizer()
tokenizer.train(files=["train.en", "train.de"], vocab_size=37000, min_frequency=2,
                special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
```

**Verification:** Tokenized sequences are list of integers, vocab size matches expected value.

---

## Phase 1: Core Mathematical Building Blocks

### Step 1: Implement Scaled Dot-Product Attention

This is the single most important unit. You will implement it **in isolation** with synthetic tensors and verify the shape/range correctness.

**File:** `modules/attention.py`

**Mathematical formula:**
```
Attention(Q, K, V) = softmax( Q * K^T / sqrt(d_k) ) * V
```

**Implementation checklist:**
```python
def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    """
    Q: (batch, heads, seq_len_q, d_k)   or   (batch, seq_len_q, d_model) for single-head
    K: (batch, heads, seq_len_k, d_k)
    V: (batch, heads, seq_len_v, d_k)   -- seq_len_v == seq_len_k
    mask: (batch, 1, seq_len_q, seq_len_k) or None   -- True/1 means MASK (set to -inf)
    dropout: nn.Dropout or None
    Returns: (batch, heads, seq_len_q, d_k)
    """
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)   # (B, h, L_q, L_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 1, float('-inf'))       # OR: scores.masked_fill(mask == 0, -1e9)

    attn_weights = torch.softmax(scores, dim=-1)                    # (B, h, L_q, L_k)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    output = torch.matmul(attn_weights, V)                          # (B, h, L_q, d_k)
    return output, attn_weights
```

**Verification checks (run these!):**
1. **Shape test:** Feed (2, 4, 10, 64) tensors for Q, K, V. Output must be (2, 4, 10, 64). Weights must be (2, 4, 10, 10).
2. **Numerical range test:** Without mask, attention weights along dim=-1 sum to 1.0 (within 1e-6).
3. **Scale invariance test:** With Q and K drawn from N(0,1), compute variance of QK^T without scaling vs with scaling by 1/sqrt(64). Without scaling, softmax saturates. With scaling, weights should be in [0, 1] with reasonable entropy.
4. **Mask test:** With a causal mask (lower triangular), upper triangular attention weights must be exactly 0.
5. **Gradient flow test:** Create Q, K, V with `requires_grad=True`. Forward through attention, backward from output.mean(). Verify `Q.grad is not None` and gradients are finite.

### Step 2: Implement Multi-Head Attention

Wrap the scaled dot-product attention with learnable projection matrices.

**File:** `modules/attention.py` (append to same file)

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, h=8, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h

        # Linear projections for Q, K, V (combined for efficiency)
        self.W_Q = nn.Linear(d_model, d_model, bias=False)    # Actually biases are omitted in the paper
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        B = query.size(0)

        # Project and reshape to (B, h, seq, d_k)
        Q = self.W_Q(query).view(B, -1, self.h, self.d_k).transpose(1, 2)
        K = self.W_K(key).view(B, -1, self.h, self.d_k).transpose(1, 2)
        V = self.W_V(value).view(B, -1, self.h, self.d_k).transpose(1, 2)

        x, attn = scaled_dot_product_attention(Q, K, V, mask, self.dropout)

        # (B, h, L, d_k) -> (B, L, h*d_k) -> (B, L, d_model)
        x = x.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.W_O(x)
```

**Verification:**
- Run with random input (2, 20, 512), verify output shape is (2, 20, 512)
- Check that `W_Q`, `W_K`, `W_V`, `W_O` all have shape (512, 512)
- Verify number of parameters: 4 * 512 * 512 = 1,048,576 per MultiHeadAttention layer

### Step 3: Implement Position-wise Feed-Forward Network

**File:** `modules/ffn.py`

```python
class PositionwiseFFN(nn.Module):
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.dropout(torch.relu(self.w1(x))))
```

**Verification:** For input (2, 20, 512), intermediate shape is (2, 20, 2048), output is (2, 20, 512).

### Step 4: Implement Positional Encoding

**File:** `modules/positional_encoding.py`

```python
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()          # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *        # (d_model/2,)
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)                      # Even indices
        pe[:, 1::2] = torch.cos(position * div_term)                      # Odd indices
        pe = pe.unsqueeze(0)                                              # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, seq_len, d_model)
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
```

**Verification:**
- Plot `self.pe[0, :, 0:4]` -- you should see four sinusoidal waves with different frequencies
- Check that adjacent dimensions (2i, 2i+1) form sin/cos pairs
- Verify that for a given position, the encoding is unique (dot product between different positions varies smoothly with distance)

### Step 5: Implement Layer Normalization and Residual Dropout

The paper uses `LayerNorm(x + Dropout(Sublayer(x)))`. Verify that `nn.LayerNorm(d_model)` from PyTorch is sufficient (it is -- PyTorch LayerNorm operates over the last dimension, which is correct).

---

## Phase 2: Assemble Encoder and Decoder

### Step 6: Build the Encoder Layer

**File:** `models/encoder.py`

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)     # Used on residual paths (note: paper uses same dropout in all places)

    def forward(self, x, mask=None):
        # Sublayer 1: Self-Attention with residual + norm
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, mask)))
        # Sublayer 2: FFN with residual + norm
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x
```

**Verification:** Feed random tensor (2, 30, 512) through 6 stacked encoder layers. Output shape (2, 30, 512). Parameters: ~1.05M per layer for attention + ~2.1M per layer for FFN.

### Step 7: Build the Decoder Layer

**File:** `models/decoder.py`

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)      # Masked
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)     # Encoder-decoder
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        # Sublayer 1: Masked self-attention
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        # Sublayer 2: Cross-attention (Q from decoder, K/V from encoder)
        x = self.norm2(x + self.dropout(self.cross_attn(x, encoder_output, encoder_output, src_mask)))
        # Sublayer 3: FFN
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x
```

**Key detail -- The causal mask (for decoder self-attention):**
```python
def subsequent_mask(size):
    """Creates a lower-triangular mask (batch, 1, size, size)"""
    attn_shape = (1, size, size)
    mask = torch.triu(torch.ones(attn_shape), diagonal=1).bool()
    return mask  # True means "mask it out" -> becomes -inf before softmax
```

For training, the decoder sees the full target sequence at once, but the causal mask prevents each position from attending to future positions. This is the "teacher-forcing" paradigm.

**Verification:** With a causal mask of size 5, position 3 should only attend to positions 0, 1, 2, 3. Check attention weights: position 3's attention to position 4 is exactly 0.

---

## Phase 3: Assemble the Full Transformer

### Step 8: Build the Complete Transformer Model

**File:** `models/transformer.py`

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, N=6, h=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.src_embed = nn.Embedding(src_vocab, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model)
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, h, d_ff, dropout) for _ in range(N)])
        self.out_proj = nn.Linear(d_model, tgt_vocab)
        self.d_model = d_model

        # Weight tying: share src_embed.weight and out_proj.weight
        self.src_embed.weight = self.tgt_embed.weight       # Shared source-target embedding
        self.out_proj.weight = self.tgt_embed.weight        # Tied with output projection

    def encode(self, src, src_mask):
        x = self.src_embed(src) * math.sqrt(self.d_model)   # Scale embeddings!
        x = self.pos_encoding(x)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, memory, src_mask, tgt_mask):
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        for layer in self.decoder_layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)
        output = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.out_proj(output)
```

**Parameter count verification:**
- Base model (N=6, d_model=512, d_ff=2048, h=8, vocab=37000):
  - Embedding: 37000 * 512 = 18.94M
  - Each encoder layer: ~3.15M * 6 = 18.9M
  - Each decoder layer: ~4.2M * 6 = 25.2M
  - Total (shared params removed): ~65M

### Step 9: Implement the Mask, Label Smoothing, and Loss

**Padding mask:**
```python
def create_pad_mask(seq, pad_idx=1):
    # seq: (B, L) -> mask: (B, 1, 1, L) or (B, 1, L, L)
    return (seq == pad_idx).unsqueeze(1).unsqueeze(2)  # True where NOT attend
```

**Label Smoothing Cross-Entropy Loss:**
```python
class LabelSmoothingLoss(nn.Module):
    def __init__(self, n_classes, smoothing=0.1, pad_idx=1):
        super().__init__()
        self.smoothing = smoothing
        self.n_classes = n_classes
        self.pad_idx = pad_idx

    def forward(self, pred, target):
        # pred: (B * L, vocab_size), target: (B * L,)
        # Create smoothed labels
        confidence = 1.0 - self.smoothing
        smooth_val = self.smoothing / (self.n_classes - 1)
        one_hot = torch.zeros_like(pred).scatter_(1, target.unsqueeze(1), 1)
        smoothed = one_hot * confidence + (1 - one_hot) * smooth_val
        # Special handling for pad
        smoothed[:, self.pad_idx] = 0

        log_probs = torch.log_softmax(pred, dim=-1)
        loss = -(smoothed * log_probs).sum(dim=-1)

        # Mask padding
        mask = (target != self.pad_idx).float()
        return (loss * mask).sum() / mask.sum()
```

---

## Phase 4: Training Loop

### Step 10: Implement the Optimizer with Learning Rate Schedule

```python
class NoamOpt:
    """The learning rate schedule from Section 5.3 of the paper."""
    def __init__(self, model_size, factor, warmup_steps, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self._rate = 0
        self.warmup_steps = warmup_steps
        self.model_size = model_size
        self.factor = factor

    def step(self):
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        if step is None:
            step = self._step
        return self.factor * (self.model_size ** (-0.5) *
                min(step ** (-0.5), step * self.warmup_steps ** (-1.5)))

    def zero_grad(self):
        self.optimizer.zero_grad()
```

**Verification:** Plot the learning rate curve. It should:
- Increase linearly from 0 to ~6e-4 over the first 4000 steps (for d_model=512)
- Then decay as ~1/sqrt(step) after step 4000

### Step 11: Write the Training Loop

```python
def train_epoch(model, dataloader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0
    total_tokens = 0

    for step, batch in enumerate(dataloader):
        src, tgt = batch
        src, tgt = src.to(device), tgt.to(device)

        # Teacher forcing: decoder input is tgt[:-1], labels are tgt[1:]
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        src_mask = create_pad_mask(src)          # (B, 1, 1, L_src)
        tgt_mask = create_pad_mask(tgt_input)    # Padding mask
        tgt_mask = tgt_mask | subsequent_mask(tgt_input.size(1)).to(device)  # + Causal mask

        optimizer.zero_grad()
        pred = model(src, tgt_input, src_mask, tgt_mask)  # (B, L_tgt-1, vocab)

        loss = loss_fn(pred.contiguous().view(-1, pred.size(-1)),
                       tgt_output.contiguous().view(-1))

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_tokens += tgt_output.ne(pad_idx).sum().item()

        # Log every N steps
        if step % 50 == 0:
            print(f"Step {step}, Loss: {loss.item():.4f}, LR: {optimizer._rate:.6f}")

    return total_loss / total_tokens  # Perplexity-approximating average loss
```

### Step 12: Log Loss Curve

Use TensorBoard or a simple CSV logger:

```python
import csv
with open('train_log.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['step', 'loss', 'lr', 'epoch'])
    # ... log each step
```

**Expected behavior of the loss curve:**
1. Initial loss: ~log(vocab_size) ~= 10.5 (random guess)
2. Rapid decrease in first ~1000 steps
3. More gradual decrease 1000-10000 steps
4. Slow convergence after 10000 steps
5. The curve should be monotonic but noisy (due to mini-batch variance)

**Plot:**
```python
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv('train_log.csv')
plt.plot(df['step'], df['loss'])
plt.xlabel('Training Step')
plt.ylabel('Cross-Entropy Loss')
plt.title('Transformer Training Loss Curve')
plt.savefig('loss_curve.png')
```

---

## Phase 5: Evaluation -- BLEU Score (Table 2 Reproduction)

### Step 13: Implement Beam Search Decoding

```python
def greedy_decode(model, src, src_mask, max_len, start_symbol, end_symbol, device):
    """Simple greedy decode for quick testing."""
    model.eval()
    memory = model.encode(src, src_mask)
    ys = torch.ones(1, 1).fill_(start_symbol).long().to(device)

    for i in range(max_len - 1):
        tgt_mask = subsequent_mask(ys.size(1)).to(device)
        out = model.decode(ys, memory, src_mask, tgt_mask)
        prob = model.out_proj(out[:, -1])           # Only last token
        _, next_word = torch.max(prob, dim=1)
        ys = torch.cat([ys, next_word.unsqueeze(0)], dim=1)
        if next_word == end_symbol:
            break
    return ys
```

**Beam search** (for matching Table 2):
- Beam size = 4
- Length penalty alpha = 0.6 (score = log_prob / ((5 + length)^alpha / (5 + 1)^alpha))
- Early stopping when first EOS is generated (not necessarily all beams)
- Max decode length = src_len + 50

### Step 14: Compute BLEU Score

Use `sacrebleu` for a standardized evaluation:

```python
import sacrebleu
# detokenize predictions
pred_tokens = [tokenizer.decode(seq) for seq in predictions]
ref_tokens = [[tokenizer.decode(seq) for seq in refs]]   # If multiple references
bleu = sacrebleu.corpus_bleu(pred_tokens, ref_tokens, lowercase=True, tokenize='13a')
print(f"BLEU: {bleu.score:.1f}")
```

**Target BLEU values (from Table 2):**
| Task | Base Model | Big Model |
|------|-----------|-----------|
| EN-DE (WMT14) | 27.3 | 28.4 |
| EN-FR (WMT14) | 38.1 | 41.0 |

**Realistic expectations for IWSLT 2016 EN-DE:**
- Transformer base (~65M params): ~34 BLEU (on IWSLT test set, this is a different dataset from WMT14)

### Step 15: Checkpoint Averaging

The paper averages the last 5 checkpoints (saved every 10 minutes). Implementation:

```python
def average_checkpoints(checkpoint_paths):
    avg_state = None
    for path in checkpoint_paths:
        state = torch.load(path, map_location='cpu')
        if avg_state is None:
            avg_state = {k: v.clone().float() for k, v in state.items()}
        else:
            for k in avg_state:
                avg_state[k] += state[k].float()
    for k in avg_state:
        avg_state[k] /= len(checkpoint_paths)
    return avg_state
```

---

## Phase 6: Ablation Study -- Verifying Sub-Component Importance

### Step 16: Optional Ablation Experiments

For deeper understanding, reproduce selected rows from Table 3 of the paper:

| Experiment | What to Change | Expected BLEU Drop |
|------------|---------------|--------------------|
| No positional encoding | Remove `PosEnc` entirely | Significant drop |
| Single attention head (h=1) | Set h=1, d_k=d_model=512 | ~0.5-1.5 BLEU drop on WMT14 |
| d_k=16, h=32 (same total) | Change h | Small change |
| Post-LN vs Pre-LN | Swap norm position | Training stability change |

---

## Summary: Execution Order

```
Step 0.1  -> Step 0.2  -> Step 0.3     (Environment + Data)
Step 1    -> Step 2    -> Step 3        (Core building blocks: Attention, FFN)
Step 4    -> Step 5                     (Pos Encoding, LayerNorm)
Step 6    -> Step 7                     (Encoder + Decoder)
Step 8    -> Step 9                     (Full Transformer + Loss)
Step 10   -> Step 11   -> Step 12       (Training + Loss Curve)
Step 13   -> Step 14   -> Step 15       (Evaluation: BLEU)
Step 16   [optional]                    (Ablation)
```

Each step depends only on previous steps. Test each step in isolation before moving on. Every step has a concrete numerical verification that proves correctness.
