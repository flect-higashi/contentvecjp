"""
Train a CTC decoder on top of a pre-trained ContentVec/ other encoder.

Copyright (c) 2025 Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import math
from typing import List, Optional
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm

from models import EncoderWrapper, EncoderCTCModel
from utils import (
    build_char_vocab_from_manifests,
    ids_to_text,
    compute_cer,
    compute_wer,
    ctc_greedy_decode,
    ctc_beam_search_decode,
)
from dataset import JSUTDataset, jsut_collate_fn


def train_one_epoch(
    model: EncoderCTCModel,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: str = "cuda",
    blank_id: int = 0,
    accumulation_steps: int = 1,
    max_grad_norm: float = 5.0,
):
    """
    Train model for one epoch with gradient accumulation.

    Parameters
    ----------
    model : EncoderCTCModel
        The CTC model to train.
    loader : DataLoader
        Training data loader.
    optimizer : optim.Optimizer
        Optimizer for training.
    device : str, optional
        Device to use, by default "cuda".
    blank_id : int, optional
        Blank token ID for CTC, by default 0.
    accumulation_steps : int, optional
        Number of micro-batches to accumulate before optimizer step,
        by default 1.
    max_grad_norm : float, optional
        Maximum gradient norm for clipping, by default 5.0.

    Returns
    -------
    float
        Average training loss for the epoch.
    """
    model.train()
    ctc_loss_fn = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    total_loss = 0.0
    total_utt = 0
    accumulated_loss = 0.0

    optimizer.zero_grad()

    pbar = tqdm(loader, desc="Training", leave=True)
    for batch_idx, batch in enumerate(pbar):
        wav = batch["waveform"].to(device)
        wav_lens = batch["waveform_lens"].to(device)
        labels = batch["labels"].to(device)
        label_lens = batch["label_lens"].to(device)

        logits, logit_lens = model(wav, wav_lens)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)

        loss = ctc_loss_fn(log_probs, labels, logit_lens, label_lens)

        # Skip batch if loss is inf or nan
        if torch.isinf(loss) or torch.isnan(loss):
            tqdm.write(f"  [Warning] Skipping batch {batch_idx}: "
                       f"loss={loss.item()}")
            optimizer.zero_grad()
            continue

        # Scale loss by accumulation steps for proper averaging
        scaled_loss = loss / accumulation_steps
        scaled_loss.backward()

        bsz = wav.size(0)
        total_loss += loss.item() * bsz
        total_utt += bsz
        accumulated_loss += loss.item()

        # Perform optimizer step after accumulating gradients
        if (batch_idx + 1) % accumulation_steps == 0:
            # Clip gradients to prevent exploding gradients
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=max_grad_norm
            )

            optimizer.step()
            optimizer.zero_grad()

            # Update progress bar with accumulated loss
            avg_loss = total_loss / max(total_utt, 1)
            step_loss = accumulated_loss / accumulation_steps
            pbar.set_postfix({
                "step_loss": f"{step_loss:.4f}",
                "avg_loss": f"{avg_loss:.4f}",
                "grad": f"{grad_norm:.2f}"
            })
            accumulated_loss = 0.0

    # Handle remaining gradients if total batches not divisible by
    # accumulation_steps
    remaining_steps = len(loader) % accumulation_steps
    if remaining_steps != 0:
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        )
        optimizer.step()
        optimizer.zero_grad()

    return total_loss / max(total_utt, 1)


def evaluate_model(
    model: EncoderCTCModel,
    loader: DataLoader,
    id2char: List[str],
    device: str = "cuda",
    blank_id: int = 0,
    max_batches: Optional[int] = None,
    use_beam_search: bool = False,
    beam_width: int = 10,
):
    """
    Evaluate model on given data loader.

    Parameters
    ----------
    model : EncoderCTCModel
        The CTC model to evaluate.
    loader : DataLoader
        Evaluation data loader.
    id2char : List[str]
        ID to character mapping.
    device : str, optional
        Device to use, by default "cuda".
    blank_id : int, optional
        Blank token ID for CTC, by default 0.
    max_batches : Optional[int], optional
        Maximum number of batches to evaluate, by default None.
    use_beam_search : bool, optional
        Whether to use beam search decoding, by default False.
    beam_width : int, optional
        Beam width for beam search, by default 10.

    Returns
    -------
    tuple
        (loss, CER, WER) scores.
    """
    model.eval()
    ctc_loss_fn = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    all_refs: List[str] = []
    all_hyps: List[str] = []
    total_loss = 0.0
    total_utt = 0

    pbar = tqdm(loader, desc="Evaluating", leave=True)
    with torch.no_grad():
        for bidx, batch in enumerate(pbar):
            if max_batches is not None and bidx >= max_batches:
                break

            wav = batch["waveform"].to(device)
            wav_lens = batch["waveform_lens"].to(device)
            labels = batch["labels"].to(device)
            label_lens = batch["label_lens"].to(device)
            refs = batch["texts"]

            logits, logit_lens = model(wav, wav_lens)

            # Calculate validation loss
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = ctc_loss_fn(log_probs, labels, logit_lens, label_lens)

            bsz = wav.size(0)
            total_loss += loss.item() * bsz
            total_utt += bsz

            # Decode using beam search or greedy
            if use_beam_search:
                decoded_ids = ctc_beam_search_decode(
                    logits, logit_lens,
                    blank_id=blank_id,
                    beam_width=beam_width
                )
            else:
                decoded_ids = ctc_greedy_decode(
                    logits, logit_lens, blank_id=blank_id
                )

            hyps = [ids_to_text(seq, id2char) for seq in decoded_ids]

            all_refs.extend(refs)
            all_hyps.extend(hyps)

            # Show loss and sample count in progress bar
            avg_loss = total_loss / max(total_utt, 1)
            pbar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "samples": len(all_refs)
            })

            # Print sample predictions periodically
            if bidx % 10 == 0 and len(refs) > 0:
                ref_sample = refs[0][:30]
                hyp_sample = hyps[0][:30] if hyps[0] else "(empty)"
                tqdm.write(f"  [Sample] ref: {ref_sample}")
                tqdm.write(f"  [Sample] hyp: {hyp_sample}")

    avg_loss = total_loss / max(total_utt, 1)
    cer = compute_cer(all_refs, all_hyps)
    wer_score = compute_wer(all_refs, all_hyps)
    return avg_loss, cer, wer_score


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--contentvec_ckpt", type=str,
                        required=False, default="")
    parser.add_argument("--mode", type=str,
                        choices=["train", "eval"], default="train")
    parser.add_argument("--train_manifest", type=str, default="")
    parser.add_argument("--valid_manifest", type=str, default="")
    parser.add_argument("--test_manifest", type=str, default="")
    parser.add_argument("--output", type=Path, default=Path("./result"))
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--accumulation_steps", type=int, default=1,
                        help="Number of micro-batches for gradient "
                             "accumulation. Effective batch size = "
                             "batch_size * accumulation_steps")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_grad_norm", type=float, default=5.0,
                        help="Maximum gradient norm for clipping")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_beam_search", action="store_true",
                        help="Use beam search decoding instead of greedy")
    parser.add_argument("--beam_width", type=int, default=10,
                        help="Beam width for beam search decoding")
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"[Main] Using device: {device}")
    print(f"[Main] Micro-batch size: {args.batch_size}")
    print(f"[Main] Accumulation steps: {args.accumulation_steps}")
    print(f"[Main] Effective batch size: "
          f"{args.batch_size * args.accumulation_steps}")
    print(f"[Main] Learning rate: {args.lr}")
    print(f"[Main] Max gradient norm: {args.max_grad_norm}")

    args.output.mkdir(parents=True, exist_ok=True)

    # 1) Vocab
    char2id, id2char = build_char_vocab_from_manifests(
        [args.train_manifest, args.valid_manifest]
    )
    vocab_size = len(id2char)

    # 2) Datasets & loaders
    if args.mode == "train":
        if args.train_manifest == "" or args.valid_manifest == "":
            raise ValueError(
                "[Main] train_manifest and valid_manifest must be "
                "provided in train mode."
            )
        train_dataset = JSUTDataset(
            args.train_manifest, char2id, sample_rate=args.sample_rate)
        valid_dataset = JSUTDataset(
            args.valid_manifest, char2id, sample_rate=args.sample_rate)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=jsut_collate_fn,
            num_workers=4,
        )
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=jsut_collate_fn,
            num_workers=4,
        )
    elif args.mode == "eval":
        if args.test_manifest == "":
            raise ValueError(
                "[Main] test_manifest must be provided in eval mode."
            )
        test_dataset = JSUTDataset(
            args.test_manifest, char2id, sample_rate=args.sample_rate)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=jsut_collate_fn,
            num_workers=4,
        )

    # 3) ContentVec encoder & ASR model
    encoder = EncoderWrapper(args.model, args.contentvec_ckpt, device=device)
    encoder.to(device)

    model = EncoderCTCModel(
        encoder=encoder,
        vocab_size=vocab_size,
        device=device,
    ).to(device)

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01
    )

    best_valid_cer = math.inf
    best_path = f"{args.output}/best_{args.model}_ctc.pt"

    # 4) Training loop
    if args.mode == "train":
        for epoch in range(1, args.epochs + 1):
            current_lr = optimizer.param_groups[0]['lr']
            print(f"\n===== Epoch {epoch}/{args.epochs} (lr={current_lr:.6f}) "
                  f"=====")

            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device=device,
                accumulation_steps=args.accumulation_steps,
                max_grad_norm=args.max_grad_norm,
            )
            print(f"[Epoch {epoch}] train_loss={train_loss:.4f}")

            valid_loss, cer, wer_score = evaluate_model(
                model, valid_loader, id2char, device=device, blank_id=0,
                use_beam_search=args.use_beam_search,
                beam_width=args.beam_width
            )
            print(
                f"[Epoch {epoch}] valid_loss={valid_loss:.4f}, "
                f"CER={cer*100:.2f}%, WER={wer_score*100:.2f}%"
            )

            if cer < best_valid_cer:
                best_valid_cer = cer
                torch.save(model.state_dict(), best_path)
                print(f"[Epoch {epoch}] New best CER, saved to {best_path}")

        print(
            f"\n[Main] Training done. Best valid CER={best_valid_cer*100:.2f}%"
        )

    # 5) Load best model & evaluate on test
    if args.mode == "eval":
        print("\n[Main] Evaluating on test set with best checkpoint...")
        model.load_state_dict(torch.load(
            best_path, map_location="cpu", weights_only=False))
        test_loss, cer, wer_score = evaluate_model(
            model, test_loader, id2char, device=device, blank_id=0)
        print(
            f"[Test] loss={test_loss:.4f}, "
            f"CER={cer*100:.2f}%, WER={wer_score*100:.2f}%"
        )


if __name__ == "__main__":
    main()
