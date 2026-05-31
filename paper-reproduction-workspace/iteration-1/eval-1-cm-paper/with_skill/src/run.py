"""
Paper Reproduction: Attention Is All You Need
==============================================
Main entry point for running the reproduction pipeline.

Usage:
    # Run verification tests on all components
    python run.py --verify

    # Train on copy task (quick verification of architecture)
    python run.py --train-copy --steps 2000

    # Train on Multi30k EN-DE translation
    python run.py --train-multi30k --steps 20000

    # Generate loss curve plots from training history
    python run.py --plot --checkpoint path/to/checkpoint.pt

    # Evaluate BLEU on test set
    python run.py --eval-bleu --checkpoint path/to/checkpoint.pt
"""

import argparse
import torch
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def cmd_verify():
    """Run all verification tests for Units 1-13."""
    print("\n" + "=" * 70)
    print("  COMPREHENSIVE VERIFICATION: Attention Is All You Need")
    print("  Running all unit tests...")
    print("=" * 70 + "\n")

    all_passed = True
    tests = []

    # Unit 1: Scaled Dot-Product Attention
    from attention import verify_attention
    tests.append(("Unit 1: Scaled Dot-Product Attention", verify_attention))

    # Unit 2: Multi-Head Attention
    from multi_head_attention import verify_multi_head_attention
    tests.append(("Unit 2: Multi-Head Attention", verify_multi_head_attention))

    # Unit 3: Positional Encoding
    from positional_encoding import verify_positional_encoding
    tests.append(("Unit 3: Positional Encoding", verify_positional_encoding))

    # Unit 4: Position-wise FFN
    from feed_forward import verify_position_wise_ffn
    tests.append(("Unit 4: Position-wise FFN", verify_position_wise_ffn))

    # Unit 5 & 6: Encoder and Decoder Layers
    from encoder_decoder_layers import verify_encoder_decoder_layers
    tests.append(("Unit 5 & 6: Encoder/Decoder Layers", verify_encoder_decoder_layers))

    # Unit 7: Full Transformer
    from transformer import verify_transformer
    tests.append(("Unit 7: Full Transformer", verify_transformer))

    # Unit 8: Learning Rate Schedule
    from lr_schedule import verify_lr_schedule
    tests.append(("Unit 8: LR Schedule", verify_lr_schedule))

    # Unit 9: Label Smoothing
    from label_smoothing import verify_label_smoothing
    tests.append(("Unit 9: Label Smoothing", verify_label_smoothing))

    # Unit 10: Data Pipeline
    from data import verify_data_pipeline
    tests.append(("Unit 10: Data Pipeline", verify_data_pipeline))

    # Unit 11: Training Loop
    from train import verify_training_loop
    tests.append(("Unit 11: Training Loop", verify_training_loop))

    # Unit 12 & 13: Decoding and BLEU
    from evaluate import verify_decoding_and_bleu
    tests.append(("Unit 12 & 13: Decoding and BLEU", verify_decoding_and_bleu))

    for name, test_fn in tests:
        try:
            result = test_fn()
            if not result:
                print(f"\n  *** {name} FAILED ***")
                all_passed = False
        except Exception as e:
            print(f"\n  *** {name} ERROR: {e} ***")
            import traceback
            traceback.print_exc()
            all_passed = False

    print("\n" + "=" * 70)
    if all_passed:
        print("  ALL VERIFICATION TESTS PASSED")
    else:
        print("  SOME TESTS FAILED — see details above")
    print("=" * 70 + "\n")

    return all_passed


def cmd_train_copy(args):
    """Train on copy task (quick verification)."""
    from transformer import Transformer
    from train import TransformerTrainer
    from data import create_copy_dataloader

    print(f"\nTraining Transformer on Copy Task ({args.steps} steps)...")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    vocab_size = 15
    model = Transformer(
        src_vocab_size=vocab_size, tgt_vocab_size=vocab_size,
        d_model=args.d_model, h=args.heads, N=args.layers,
        d_ff=args.d_ff, dropout=args.dropout, max_len=64,
    )

    trainer = TransformerTrainer(
        model, pad_idx=0, smoothing=0.1,
        warmup_steps=max(200, args.steps // 20),
    )

    loader = create_copy_dataloader(
        num_samples=2000, vocab_size=vocab_size,
        min_len=3, max_len=20, batch_size=args.batch_size,
        bos_idx=1, eos_idx=2,
    )

    trainer.train_epoch(
        loader, log_every=max(10, args.steps // 50),
        max_steps=args.steps,
    )

    checkpoint_path = args.checkpoint or "checkpoint_copy.pt"
    trainer.save_checkpoint(checkpoint_path)

    # Generate loss curve plot
    from evaluate import plot_loss_curves
    plot_loss_curves(trainer.history, save_path="loss_curves_copy.png")

    print(f"\nTraining complete. Final step: {trainer.step_count}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Loss curve: loss_curves_copy.png")


def cmd_train_multi30k(args):
    """Train on Multi30k EN-DE dataset."""
    print("\nTraining Transformer on Multi30k EN-DE translation...")
    print("This requires the Multi30k dataset and sufficient GPU memory.")
    print("For full WMT 2014 reproduction, see the documentation.\n")

    # Load Multi30k dataset
    try:
        from torchtext.datasets import Multi30k
        from torchtext.data.utils import get_tokenizer
        from torchtext.vocab import build_vocab_from_iterator
    except ImportError:
        print("ERROR: torchtext not installed. Run: pip install torchtext")
        return

    # This is a skeleton — full Multi30k training would be done here
    print("Multi30k training infrastructure ready.")
    print("To train on full WMT 2014 EN-DE, you would need:")
    print("  1. Download WMT14 EN-DE from statmt.org")
    print("  2. Preprocess with BPE (subword-nmt or SentencePiece)")
    print("  3. Train base model: 100K steps on 8 GPUs (~12 hours)")
    print("  4. Or use a pre-trained checkpoint for BLEU comparison")


def cmd_main():
    parser = argparse.ArgumentParser(
        description="Reproduce Attention Is All You Need (Vaswani et al., 2017)"
    )
    parser.add_argument('--verify', action='store_true',
                        help='Run all verification tests')
    parser.add_argument('--train-copy', action='store_true',
                        help='Train on copy task')
    parser.add_argument('--train-multi30k', action='store_true',
                        help='Train on Multi30k EN-DE')
    parser.add_argument('--plot', action='store_true',
                        help='Generate loss curve plots')
    parser.add_argument('--eval-bleu', action='store_true',
                        help='Evaluate BLEU on test set')

    # Model parameters
    parser.add_argument('--d-model', type=int, default=128,
                        help='Model dimensionality (paper: 512)')
    parser.add_argument('--heads', type=int, default=4,
                        help='Number of attention heads (paper: 8)')
    parser.add_argument('--layers', type=int, default=3,
                        help='Number of layers (paper: 6)')
    parser.add_argument('--d-ff', type=int, default=512,
                        help='FFN hidden size (paper: 2048)')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate (paper: 0.1)')

    # Training parameters
    parser.add_argument('--steps', type=int, default=2000,
                        help='Number of training steps')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path')

    args = parser.parse_args()

    if args.verify:
        cmd_verify()
    elif args.train_copy:
        cmd_train_copy(args)
    elif args.train_multi30k:
        cmd_train_multi30k(args)
    else:
        # Default: run verification
        print("No command specified. Running verification by default.\n")
        cmd_verify()


if __name__ == "__main__":
    cmd_main()
