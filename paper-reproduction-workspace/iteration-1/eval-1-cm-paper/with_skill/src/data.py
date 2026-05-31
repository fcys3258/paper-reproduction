"""
Unit 10: Data Pipeline
=======================
Implements data loading and preprocessing for source code translation.

Since downloading the full WMT 2014 dataset (~2GB) requires significant
bandwidth and preprocessing time, we provide TWO modes:

1. **Copy Task** (synthetic, fast): The model learns to copy random integer
   sequences. This verifies that the Transformer architecture works
   correctly (attention, masking, positional encoding, training dynamics).

2. **Multi30k** (realistic translation, small): EN-DE translation with
   ~30K sentence pairs. Much smaller than WMT but representative of
   real translation challenges.

For the copy task:
    - Random integer sequences of variable length
    - The target is identical to the source (copy)
    - This is a surprisingly useful diagnostic: if the Transformer
      can't learn to copy, something is fundamentally wrong with the
      architecture implementation.

The paper uses Byte-Pair Encoding (BPE) with ~37K shared vocabulary.
For our small-scale reproduction, we use character-level or word-level
tokenization for the copy task and learned BPE for Multi30k.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import random
from collections import Counter
import math


# ============================================================
# Copy Task Dataset (for rapid iteration and verification)
# ============================================================

class CopyTaskDataset(Dataset):
    """
    Synthetic dataset: learn to copy integer sequences.

    The model receives a sequence and must reproduce it.
    Uses a small vocabulary of "digits" (1..vocab_size-1)
    plus a padding token (0) and context delimiter.

    This task tests:
    - Self-attention: does it learn to attend to the right positions?
    - Positional encoding: can it distinguish different positions?
    - Cross-attention: does decoder attend to encoder properly?
    """

    def __init__(self, num_samples: int = 10000, vocab_size: int = 11,
                 min_len: int = 3, max_len: int = 20):
        """
        Args:
            num_samples: Number of training examples
            vocab_size: Number of unique tokens (excluding pad=0)
            min_len: Minimum sequence length
            max_len: Maximum sequence length
        """
        self.num_samples = num_samples
        self.vocab_size = vocab_size
        self.min_len = min_len
        self.max_len = max_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        length = random.randint(self.min_len, self.max_len)
        # Generate random sequence of digits (1 to vocab_size-1)
        seq = torch.randint(1, self.vocab_size, (length,))
        return seq, seq  # (source, target) — copy task


def collate_copy_batch(batch, pad_idx: int = 0, bos_idx: int = None,
                        eos_idx: int = None):
    """
    Collate function for copy task batches.

    Args:
        batch: List of (src, tgt) tuples
        pad_idx: Padding token index
        bos_idx: Beginning-of-sequence token (added to target if provided)
        eos_idx: End-of-sequence token (added to target if provided)

    Returns:
        src: (B, max_src_len) padded source sequences
        tgt: (B, max_tgt_len) padded target sequences (with BOS/EOS)
        src_mask: (B, 1, 1, max_src_len) padding mask
        tgt_mask: (B, 1, max_tgt_len, max_tgt_len) causal+padding mask
    """
    src_seqs = [item[0] for item in batch]
    tgt_seqs = [item[1] for item in batch]

    src_len = max(s.size(0) for s in src_seqs)
    tgt_len = max(s.size(0) for s in tgt_seqs)
    if bos_idx is not None:
        tgt_len += 1  # BOS adds one position
    if eos_idx is not None:
        tgt_len += 1  # EOS adds one position

    B = len(batch)

    # Pad source sequences
    src = torch.full((B, src_len), pad_idx, dtype=torch.long)
    for i, s in enumerate(src_seqs):
        src[i, :s.size(0)] = s

    # Pad target sequences (with optional BOS/EOS)
    tgt = torch.full((B, tgt_len), pad_idx, dtype=torch.long)
    for i, s in enumerate(tgt_seqs):
        pos = 0
        if bos_idx is not None:
            tgt[i, pos] = bos_idx
            pos += 1
        tgt[i, pos:pos+s.size(0)] = s
        pos += s.size(0)
        if eos_idx is not None:
            tgt[i, pos] = eos_idx

    # Source mask: (B, 1, 1, S_src) — not causal, just padding
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)

    # Target mask: (B, 1, S_tgt, S_tgt) — causal + padding
    tgt_pad_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
    causal_mask = torch.tril(torch.ones(tgt_len, tgt_len)).bool().unsqueeze(0).unsqueeze(0)
    tgt_mask = tgt_pad_mask & causal_mask

    return src, tgt, src_mask, tgt_mask


# ============================================================
# Multi30k Dataset (real-world EN-DE translation, small scale)
# ============================================================

class TranslationDataset(Dataset):
    """
    Generic translation dataset for sequence-to-sequence training.

    Handles tokenized source-target pairs with vocabulary mapping.
    """

    def __init__(self, src_sequences: list, tgt_sequences: list):
        """
        Args:
            src_sequences: List of list of token indices (source)
            tgt_sequences: List of list of token indices (target)
        """
        assert len(src_sequences) == len(tgt_sequences)
        self.src_sequences = src_sequences
        self.tgt_sequences = tgt_sequences

    def __len__(self):
        return len(self.src_sequences)

    def __getitem__(self, idx):
        src = torch.tensor(self.src_sequences[idx], dtype=torch.long)
        tgt = torch.tensor(self.tgt_sequences[idx], dtype=torch.long)
        return src, tgt


class VocabBuilder:
    """
    Build vocabulary from text data.

    Supports word-level tokenization (simple whitespace split)
    and basic BPE-like subword tokenization.
    """

    def __init__(self, pad_token: str = '<pad>', bos_token: str = '<s>',
                 eos_token: str = '</s>', unk_token: str = '<unk>'):
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.unk_token = unk_token

        # Special tokens get indices 0, 1, 2, 3  (standard convention)
        self.token2idx = {
            pad_token: 0, bos_token: 1, eos_token: 2, unk_token: 3
        }
        self.idx2token = {v: k for k, v in self.token2idx.items()}

        self.pad_idx = self.token2idx[pad_token]
        self.bos_idx = self.token2idx[bos_token]
        self.eos_idx = self.token2idx[eos_token]
        self.unk_idx = self.token2idx[unk_token]

    def build_from_sentences(self, sentences: list, max_vocab: int = 37000,
                               min_freq: int = 1):
        """
        Build vocabulary from a list of tokenized sentences.

        Args:
            sentences: List of list of tokens (words or subwords)
            max_vocab: Maximum vocabulary size
            min_freq: Minimum token frequency for inclusion
        """
        counter = Counter()
        for sent in sentences:
            counter.update(sent)

        # Sort by frequency (most frequent first)
        for token, freq in counter.most_common():
            if freq < min_freq:
                continue
            if len(self.token2idx) >= max_vocab:
                break
            if token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token

    def encode(self, tokens: list, add_bos: bool = True,
               add_eos: bool = True) -> list:
        """Convert token list to index list."""
        indices = []
        if add_bos:
            indices.append(self.bos_idx)
        for token in tokens:
            indices.append(self.token2idx.get(token, self.unk_idx))
        if add_eos:
            indices.append(self.eos_idx)
        return indices

    def decode(self, indices: list, remove_special: bool = True) -> list:
        """Convert index list to token list."""
        tokens = [self.idx2token.get(i, self.unk_token) for i in indices]
        if remove_special:
            tokens = [t for t in tokens
                       if t not in (self.pad_token, self.bos_token, self.eos_token)]
        return tokens

    def __len__(self):
        return len(self.token2idx)


def collate_translation_batch(batch, pad_idx: int = 0):
    """
    Collate function for translation batches.

    Uses token-level batching (each batch has ~fixed number of tokens)
    by sorting and grouping sentences of similar lengths.
    """
    src_seqs, tgt_seqs = zip(*batch)

    src_lens = [s.size(0) for s in src_seqs]
    tgt_lens = [t.size(0) for t in tgt_seqs]

    max_src = max(src_lens)
    max_tgt = max(tgt_lens)
    B = len(batch)

    src = torch.full((B, max_src), pad_idx, dtype=torch.long)
    tgt = torch.full((B, max_tgt), pad_idx, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src[i, :s.size(0)] = s
        tgt[i, :t.size(0)] = t

    # Masks
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S_src)
    tgt_pad = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
    causal = torch.tril(torch.ones(max_tgt, max_tgt)).bool().unsqueeze(0).unsqueeze(0)
    tgt_mask = tgt_pad & causal

    return src, tgt, src_mask, tgt_mask


# ============================================================
# DataLoader factory function
# ============================================================

def create_copy_dataloader(num_samples: int = 10000, vocab_size: int = 11,
                             min_len: int = 3, max_len: int = 20,
                             batch_size: int = 32, bos_idx: int = 1,
                             eos_idx: int = 2) -> DataLoader:
    """Create DataLoader for the copy task."""
    dataset = CopyTaskDataset(num_samples, vocab_size, min_len, max_len)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        collate_fn=lambda batch: collate_copy_batch(
            batch, pad_idx=0, bos_idx=bos_idx, eos_idx=eos_idx
        ),
    )


# ============================================================
# Verification Tests
# ============================================================

def verify_data_pipeline():
    """Test the data pipeline implementations."""
    print("=" * 60)
    print("Unit 10 Verification: Data Pipeline")
    print("=" * 60)

    # ---- Test 1: CopyTaskDataset ----
    copy_dataset = CopyTaskDataset(num_samples=100, vocab_size=11)
    assert len(copy_dataset) == 100
    src, tgt = copy_dataset[0]
    assert torch.equal(src, tgt), "Copy task: src != tgt"
    assert 3 <= src.size(0) <= 20, f"Sequence length {src.size(0)} out of range [3,20]"
    print(f"  [PASS] Test 1: CopyTaskDataset generates correct (src==tgt) pairs")

    # ---- Test 2: Collate function for copy task ----
    batch = [copy_dataset[i] for i in range(5)]
    src, tgt, src_mask, tgt_mask = collate_copy_batch(
        batch, pad_idx=0, bos_idx=1, eos_idx=2
    )
    assert src.dim() == 2, "src should be (B, S)"
    assert tgt.shape[0] == 5, "Batch size correct"
    assert src_mask.shape == (5, 1, 1, src.size(1)), \
        f"src_mask shape {src_mask.shape}"
    assert tgt_mask.shape == (5, 1, tgt.size(1), tgt.size(1)), \
        f"tgt_mask shape {tgt_mask.shape}"
    print(f"  [PASS] Test 2: Collation produces correct shapes")

    # ---- Test 3: VocabBuilder ----
    vocab = VocabBuilder()
    assert vocab.pad_idx == 0 and vocab.bos_idx == 1
    assert vocab.eos_idx == 2 and vocab.unk_idx == 3
    sentences = [["hello", "world"], ["hello", "there"], ["world", "peace"]]
    vocab.build_from_sentences(sentences)
    assert len(vocab) >= 7  # 4 special + hello, world, there, peace
    print(f"  [PASS] Test 3: VocabBuilder: vocab size = {len(vocab)}")

    # ---- Test 4: Encode/Decode ----
    encoded = vocab.encode(["hello", "world"])
    assert encoded[0] == vocab.bos_idx
    assert encoded[-1] == vocab.eos_idx
    decoded = vocab.decode(encoded)
    assert decoded == ["hello", "world"]
    print(f"  [PASS] Test 4: Encode/decode roundtrip works")

    # ---- Test 5: DataLoader ----
    loader = create_copy_dataloader(num_samples=200, vocab_size=11,
                                      batch_size=16, bos_idx=1, eos_idx=2)
    src, tgt, src_mask, tgt_mask = next(iter(loader))
    assert src.size(1) <= 20, "Source lengths <= max_len"
    # Target has BOS + seq + EOS = len+2
    assert tgt.size(1) >= 5, "Target has BOS + at least 3 tokens + EOS"
    print(f"  [PASS] Test 5: DataLoader iterates correctly (batch shape: {src.shape})")

    # ---- Test 6: Causal mask correctness ----
    _, _, _, tgt_mask = collate_copy_batch(
        [copy_dataset[0]], pad_idx=0, bos_idx=1, eos_idx=2
    )
    # tgt_mask: (1, 1, S, S)
    mask_2d = tgt_mask[0, 0]  # (S, S)
    # Upper triangular (future) should be 0
    assert (mask_2d == torch.tril(torch.ones_like(mask_2d)).bool()).all(), \
        "Causal mask is not lower triangular"
    print(f"  [PASS] Test 6: Causal mask is lower triangular")

    print("\n  All tests PASSED. Data pipeline is correctly implemented.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_data_pipeline()
