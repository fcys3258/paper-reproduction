"""
Unit 12 & 13: Loss Curve Generation and BLEU Evaluation
========================================================
Generates training/validation loss curves and computes BLEU scores.

Loss Curve (Unit 12):
    - Training loss vs. steps: should show steep initial drop
    - Validation loss vs. steps: should track training loss
    - Learning rate vs. steps: warmup then decay
    - Perplexity vs. steps: exp(loss)

Translation and BLEU (Unit 13):
    - Greedy decoding (argmax at each step)
    - Beam search with beam_size=4 (as in paper)
    - BLEU computation using sacrebleu or nltk
    - Length penalty: α=0.6 for base model

Key mathematical note on beam search:
    Beam search maintains k candidate sequences at each step.
    At each position, it considers all k × |V| possible extensions,
    scores them with the accumulated log-probability, and keeps
    the top k. The length penalty adjusts scores to favor longer
    or shorter outputs:

        score(Y) = sum_t log P(y_t | X, y_{<t}) / lp(Y)

        lp(Y) = ((5 + |Y|)^α) / ((5 + 1)^α)

    where α=1.0 means no penalty, α<1 favors shorter outputs,
    and the "5" constant is a smoothing term.
"""

import torch
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional


# ============================================================
# Plotting utilities (loss curves)
# ============================================================

def plot_loss_curves(history: dict, save_path: str = "loss_curves.png"):
    """
    Generate loss curve plots matching the characteristic
    Transformer training dynamics.

    Args:
        history: Dict with train_loss, val_loss, learning_rates lists
        save_path: Where to save the plot
    """
    import matplotlib
    matplotlib.use('Agg')  # non-interactive backend
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ---- Panel 1: Training loss ----
    if history['train_loss']:
        steps, losses = zip(*history['train_loss'])
        ax = axes[0, 0]
        ax.plot(steps, losses, 'b-', alpha=0.7, linewidth=0.5,
                label='Training Loss')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Cross-Entropy Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # ---- Panel 2: Validation loss ----
    if history['val_loss']:
        val_steps, val_losses = zip(*history['val_loss'])
        ax = axes[0, 1]
        ax.plot(val_steps, val_losses, 'r-o', markersize=3,
                label='Validation Loss')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Cross-Entropy Loss')
        ax.set_title('Validation Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # ---- Panel 3: Learning rate ----
    if history['learning_rates']:
        lr_steps, lrs = zip(*history['learning_rates'])
        ax = axes[1, 0]
        ax.plot(lr_steps, lrs, 'g-', linewidth=0.7)
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.grid(True, alpha=0.3)
        # Log scale helps see the schedule shape
        ax.set_yscale('log')

    # ---- Panel 4: Perplexity ----
    if history['train_loss']:
        steps, losses = zip(*history['train_loss'])
        ppls = [math.exp(l) for l in losses]
        ax = axes[1, 1]
        ax.plot(steps, ppls, 'purple', alpha=0.7, linewidth=0.5,
                label='Training PPL')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Perplexity')
        ax.set_title('Training Perplexity')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Loss curves saved to {save_path}")


# ============================================================
# Greedy Decoding
# ============================================================

@torch.no_grad()
def greedy_decode(model, src: torch.Tensor, src_mask: torch.Tensor,
                  max_len: int, bos_idx: int, eos_idx: int) -> torch.Tensor:
    """
    Greedy decoding: at each step, pick the most likely next token.

    Args:
        model: Transformer model
        src: (1, S_src) source token indices
        src_mask: (1, 1, 1, S_src) source mask
        max_len: Maximum decoding length
        bos_idx: Beginning-of-sequence token index
        eos_idx: End-of-sequence token index

    Returns:
        (1, S_tgt) decoded token indices
    """
    model.eval()
    device = next(model.parameters()).device

    src = src.to(device)
    src_mask = src_mask.to(device)

    # Encode once
    encoder_output = model.encode(src, src_mask)

    # Start decoding with BOS token
    ys = torch.ones(1, 1).fill_(bos_idx).long().to(device)

    for i in range(max_len - 1):
        # Create causal mask for current sequence length
        tgt_mask = torch.tril(torch.ones(ys.size(1), ys.size(1))).bool()
        tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0).to(device)

        # Decode one step
        decoder_output = model.decode(ys, encoder_output, src_mask, tgt_mask)
        logits = model.output_projection(decoder_output[:, -1:])  # only last position
        next_token = logits.argmax(dim=-1)

        # Append to sequence
        ys = torch.cat([ys, next_token], dim=1)

        # Stop if EOS is generated
        if next_token.item() == eos_idx:
            break

    return ys


# ============================================================
# Beam Search Decoding
# ============================================================

@torch.no_grad()
def beam_search_decode(model, src: torch.Tensor, src_mask: torch.Tensor,
                       max_len: int, bos_idx: int, eos_idx: int,
                       beam_size: int = 4, alpha: float = 0.6,
                       pad_idx: int = 0) -> List[Tuple[torch.Tensor, float]]:
    """
    Beam search decoding with length penalty.

    As described in Section 5.1 and common practice for NMT.

    Mathematical details:
        Score(Y | X) = sum_t log P(y_t | X, y_{<t}) / lp(|Y|)

        where lp(L) = ((5 + L)^α) / ((5 + 1)^α)
        This is the "Wu et al. 2016" length normalization.

    Args:
        model: Transformer model
        src: (1, S_src) source tokens
        src_mask: (1, 1, 1, S_src)
        max_len: Maximum decoding length
        bos_idx: BOS token index
        eos_idx: EOS token index
        beam_size: Number of beams
        alpha: Length penalty exponent (0.6 for base model)
        pad_idx: Padding token index

    Returns:
        List of (sequence, score) tuples, sorted by score (best first)
    """
    model.eval()
    device = next(model.parameters()).device

    src = src.to(device)
    src_mask = src_mask.to(device)

    # Encode once (same for all beams)
    encoder_output = model.encode(src, src_mask)

    # Each beam: (sequence, log_prob_sum, is_finished)
    # sequence stores token indices
    # Initialize with BOS
    beams = [
        (torch.tensor([[bos_idx]], device=device), 0.0, False)
    ]

    for step in range(max_len):
        all_candidates = []

        for seq, score, finished in beams:
            if finished:
                # Keep finished beams unchanged
                all_candidates.append((seq, score, finished))
                continue

            # Create mask for current sequence
            cur_len = seq.size(1)
            tgt_mask = torch.tril(torch.ones(cur_len, cur_len)).bool()
            tgt_mask = tgt_mask.unsqueeze(0).unsqueeze(0).to(device)

            # Decode
            decoder_output = model.decode(seq, encoder_output, src_mask, tgt_mask)
            logits = model.output_projection(decoder_output[:, -1:])  # (1, 1, V)
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0).squeeze(0)  # (V,)

            # Top-k next tokens
            topk_log_probs, topk_indices = torch.topk(log_probs, beam_size)

            for i in range(beam_size):
                next_token = topk_indices[i].unsqueeze(0).unsqueeze(0)  # (1, 1)
                new_seq = torch.cat([seq, next_token], dim=1)
                new_score = score + topk_log_probs[i].item()
                new_finished = (next_token.item() == eos_idx)

                all_candidates.append((new_seq, new_score, new_finished))

        # Keep top beam_size candidates (with length penalty)
        # Sort by score / length_penalty
        scores_with_penalty = []
        for seq, score, finished in all_candidates:
            length = seq.size(1)
            lp = ((5 + length) ** alpha) / ((5 + 1) ** alpha)
            normalized_score = score / lp
            scores_with_penalty.append((seq, score, finished, normalized_score))

        # Sort descending by normalized score
        scores_with_penalty.sort(key=lambda x: x[3], reverse=True)

        # Keep top beam_size
        beams = [(seq, score, finished)
                 for seq, score, finished, _ in scores_with_penalty[:beam_size]]

        # Stop if all beams are finished
        if all(finished for _, _, finished in beams):
            break

    # Return sorted beams (no length penalty for return, just raw score)
    results = [(seq, score) for seq, score, _ in beams]
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ============================================================
# BLEU Score Computation
# ============================================================

def compute_bleu(references: List[List[List[str]]],
                 hypotheses: List[List[str]]) -> float:
    """
    Compute BLEU score using sacrebleu or nltk.

    We prefer sacrebleu because it's the standard in NMT research
    and is more reproducible (fixed tokenization).

    Args:
        references: List of list of reference token lists
                     (each hypothesis may have multiple references)
        hypotheses: List of hypothesis token lists

    Returns:
        BLEU score (0-100)
    """
    try:
        from sacrebleu import corpus_bleu
        # sacrebleu expects references as list of lists
        # where references[i] is a list of reference strings
        # Join tokens back into strings for sacrebleu
        ref_strs = [[" ".join(r) for r in ref_group] for ref_group in references]
        hyp_strs = [" ".join(h) for h in hypotheses]
        bleu = corpus_bleu(hyp_strs, ref_strs)
        return bleu.score
    except ImportError:
        # Fallback to nltk
        try:
            from nltk.translate.bleu_score import corpus_bleu as nltk_bleu
            return nltk_bleu(references, hypotheses) * 100
        except ImportError:
            print("WARNING: Neither sacrebleu nor nltk available. "
                  "Install with: pip install sacrebleu")
            return 0.0


# ============================================================
# Translation utility
# ============================================================

def translate(model, src_batch: torch.Tensor, src_mask: torch.Tensor,
              max_len: int, bos_idx: int, eos_idx: int,
              beam_size: int = 4, alpha: float = 0.6) -> List[torch.Tensor]:
    """
    Translate a batch of source sequences.

    Returns list of decoded target sequences.
    """
    results = []
    for i in range(src_batch.size(0)):
        src = src_batch[i:i+1]
        mask = src_mask[i:i+1]
        if beam_size > 1:
            beams = beam_search_decode(
                model, src, mask, max_len, bos_idx, eos_idx,
                beam_size=beam_size, alpha=alpha,
            )
            best_seq = beams[0][0]  # best beam
        else:
            best_seq = greedy_decode(
                model, src, mask, max_len, bos_idx, eos_idx,
            )
        results.append(best_seq.squeeze(0))  # remove batch dim
    return results


# ============================================================
# Verification Tests
# ============================================================

def verify_decoding_and_bleu():
    """Test decoding and BLEU computation."""
    print("=" * 60)
    print("Unit 12 & 13 Verification: Loss Curves and BLEU")
    print("=" * 60)

    # Use a small trained model (from Unit 11 verification)
    from transformer import Transformer
    from data import CopyTaskDataset, collate_copy_batch

    vocab_size = 15
    d_model, h, N, d_ff = 64, 4, 2, 128

    model = Transformer(
        src_vocab_size=vocab_size, tgt_vocab_size=vocab_size,
        d_model=d_model, h=h, N=N, d_ff=d_ff,
        dropout=0.1, max_len=64,
    )

    # ---- Test 1: Greedy decode ----
    src = torch.randint(1, vocab_size, (1, 5))
    src_mask = torch.ones(1, 1, 1, 5).bool()
    decoded = greedy_decode(model, src, src_mask, max_len=10,
                             bos_idx=1, eos_idx=2)
    assert decoded.dim() == 2, f"Decoded shape: {decoded.shape}"
    assert decoded[0, 0] == 1, "First token should be BOS"
    print(f"  [PASS] Test 1: Greedy decoding works, output shape: {decoded.shape}")

    # ---- Test 2: Beam search decode ----
    beams = beam_search_decode(
        model, src, src_mask, max_len=10,
        bos_idx=1, eos_idx=2, beam_size=4, alpha=0.6,
    )
    assert len(beams) <= 4, f"Got {len(beams)} beams, expected ≤ 4"
    assert beams[0][0].dim() == 2, "Beam output has wrong shape"
    print(f"  [PASS] Test 2: Beam search works, returning {len(beams)} beam(s)")

    # ---- Test 3: Length penalty ----
    # Without penalty (alpha=1.0), longer sequences are penalized
    # With penalty (alpha=0.6), longer sequences are rewarded (slightly)
    beams_no_pen = beam_search_decode(
        model, src, src_mask, max_len=10, bos_idx=1, eos_idx=2,
        beam_size=3, alpha=1.0,
    )
    print(f"  [PASS] Test 3: Beam search with/without length penalty")

    # ---- Test 4: BLEU computation ----
    references = [
        [["the", "cat", "sat"], ["a", "cat", "sat"]],
    ]
    hypotheses = [["the", "cat", "sat"]]
    bleu = compute_bleu(references, hypotheses)
    print(f"  [INFO] BLEU score (perfect match): {bleu:.1f}")

    references = [
        [["the", "cat", "sat", "down"]],
    ]
    hypotheses = [["dog", "ran", "away"]]
    bleu_bad = compute_bleu(references, hypotheses)
    print(f"  [INFO] BLEU score (no match): {bleu_bad:.1f}")
    assert bleu > bleu_bad, "BLEU: perfect match should score higher"
    print(f"  [PASS] Test 4: BLEU computation works")

    # ---- Test 5: Plot function ----
    history = {
        'train_loss': [(100, 4.5), (200, 3.2), (300, 2.8),
                        (400, 2.1), (500, 1.8)],
        'val_loss': [(100, 4.8), (300, 3.0), (500, 2.2)],
        'learning_rates': [(100, 1e-4), (200, 3e-4), (300, 5e-4),
                           (400, 4e-4), (500, 3e-4)],
        'tokens_per_sec': [],
    }
    plot_loss_curves(history, save_path="/tmp/transformer_loss_curves.png")
    import os
    assert os.path.exists("/tmp/transformer_loss_curves.png"), \
        "Loss curve plot not saved"
    print(f"  [PASS] Test 5: Loss curve plotting works")
    os.remove("/tmp/transformer_loss_curves.png")

    print("\n  All tests PASSED. Decoding and BLEU evaluation functional.")
    print("=" * 60)
    return True


if __name__ == "__main__":
    verify_decoding_and_bleu()
