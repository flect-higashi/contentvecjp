from typing import List, Optional, Callable, Dict, Tuple
import torch
import editdistance
from konoha import WordTokenizer
from jiwer import wer
from dataclasses import dataclass
import heapq


# Options: "mecab", "sudachi", "jumanpp"
konoha_tokenizer = WordTokenizer(
    "sudachi", mode="C")  # or "mecab" if you prefer


def build_char_vocab_from_manifests(
    manifest_paths: List[str],
) -> Tuple[Dict[str, int], List[str]]:
    """
    Build character vocabulary from manifest files.

    The manifest format is:
        <root_path>           <- First line is root path (skip for vocab)
        <rel_path>\t<text>    <- Subsequent lines have path and transcript
        ...

    Parameters
    ----------
    manifest_paths : List[str]
        List of paths to manifest TSV files

    Returns
    -------
    Tuple[Dict[str, int], List[str]]
        (char2id, id2char) mappings where index 0 is the CTC blank token
    """
    chars = set()

    for path in manifest_paths:
        if not path:
            continue

        with open(path, "r", encoding="utf-8") as f:
            # Skip the first line (root path)
            root_line = f.readline().strip()

            for line_num, line in enumerate(f, start=2):
                line = line.strip()
                if not line:
                    continue

                parts = line.split("\t")
                if len(parts) < 2:
                    print(
                        f"[Vocab] Warning: Line {line_num} has less than "
                        f"2 columns: {line[:50]}..."
                    )
                    continue

                # Text is in the second column
                text = parts[1]
                for char in text:
                    chars.add(char)

    if len(chars) == 0:
        raise ValueError(
            "[Vocab] No characters found in manifests. "
            "Please check the manifest format."
        )

    # Sort for reproducibility
    sorted_chars = sorted(chars)

    # id2char: index 0 is blank (CTC blank token)
    id2char = ["<blank>"] + sorted_chars
    char2id = {c: i for i, c in enumerate(id2char)}

    return char2id, id2char


def text_to_ids(text: str, char2id: Dict[str, int]) -> List[int]:
    """
    Convert text to list of character IDs.

    Parameters
    ----------
    text : str
        Input text string
    char2id : dict
        Character to ID mapping

    Returns
    -------
    List[int]
        List of character IDs
    """
    ids = []
    for char in text:
        if char in char2id:
            ids.append(char2id[char])

    if len(ids) == 0:
        raise ValueError(f"[Error] Empty ids for text: '{text}'")

    return ids


def ids_to_text(ids: List[int], id2char: List[str]) -> str:
    """
    Convert list of character IDs to text string.

    Parameters
    ----------
    ids : list
        List of character IDs
    id2char : list
        ID to character mapping

    Returns
    -------
    str
        Decoded text string
    """
    return "".join(id2char[i] for i in ids if 0 <= i < len(id2char))


def compute_cer(refs: List[str], hyps: List[str]) -> float:
    """
    Compute Character Error Rate (CER).

    Parameters
    ----------
    refs : list
        List of reference texts
    hyps : list
        List of hypothesis texts

    Returns
    -------
    float
        Character Error Rate
    """
    assert len(refs) == len(hyps)
    total_edits = 0
    total_chars = 0
    for r, h in zip(refs, hyps):
        rc = list(r)
        hc = list(h)
        total_edits += editdistance.eval(rc, hc)
        total_chars += len(rc)
    return total_edits / max(total_chars, 1)


def ja_tokenize_konoha(text: str) -> List[str]:
    """
    Japanese tokenization using Konoha.

    Parameters
    ----------
    text : str
        Input text

    Returns
    -------
    list
        List of token strings.
    """
    try:
        tokens = konoha_tokenizer.tokenize(text)
        # Extract surface form from Token objects
        return [token.surface for token in tokens]
    except Exception:
        # Fallback to character-level tokenization
        return list(text)


def compute_wer(refs: List[str], hyps: List[str],
                tokenizer: Callable[[str], List[str]] = ja_tokenize_konoha) -> float:
    """
    Compute Word Error Rate (WER) for Japanese text.

    Parameters
    ----------
    refs : list
        List of reference texts
    hyps : list
        List of hypothesis texts
    tokenizer : callable, optional
        Tokenization function

    Returns
    -------
    float
        Word Error Rate
    """
    assert len(refs) == len(hyps)
    ref_tok = [" ".join(tokenizer(r)) for r in refs]
    hyp_tok = [" ".join(tokenizer(h)) for h in hyps]
    return wer(ref_tok, hyp_tok)


def ctc_greedy_decode(
    logits: torch.Tensor,
    logit_lens: torch.Tensor,
    blank_id: int = 0,
) -> List[List[int]]:
    """
    Perform CTC greedy decoding.

    Parameters
    ----------
    logits : torch.Tensor
        Model output logits of shape (batch, time, vocab).
    logit_lens : torch.Tensor
        Valid lengths for each sequence in the batch.
    blank_id : int, optional
        Blank token ID for CTC, by default 0.

    Returns
    -------
    List[List[int]]
        List of decoded token ID sequences.
    """
    # Get most likely tokens
    predictions = torch.argmax(logits, dim=-1)  # (batch, time)

    decoded_sequences = []
    for i in range(predictions.size(0)):
        seq_len = logit_lens[i].item()
        pred_seq = predictions[i, :seq_len].tolist()

        # Remove consecutive duplicates and blanks
        decoded = []
        prev_token = None
        for token in pred_seq:
            if token != blank_id and token != prev_token:
                decoded.append(token)
            prev_token = token

        decoded_sequences.append(decoded)

    return decoded_sequences


@dataclass
class BeamEntry:
    """
    Represents a beam entry for CTC beam search decoding.

    Attributes
    ----------
    sequence : Tuple[int, ...]
        Decoded token sequence (excluding blanks).
    score : float
        Log probability score of this beam.
    last_token : int
        Last emitted token (for handling duplicates).
    """
    sequence: Tuple[int, ...]
    score: float
    last_token: int

    def __lt__(self, other):
        """Compare by score for heap operations (higher is better)."""
        return self.score > other.score


def ctc_beam_search_decode(
    logits: torch.Tensor,
    logit_lens: torch.Tensor,
    blank_id: int = 0,
    beam_width: int = 10,
) -> List[List[int]]:
    """
    Perform CTC beam search decoding.

    Parameters
    ----------
    logits : torch.Tensor
        Model output logits of shape (batch, time, vocab).
    logit_lens : torch.Tensor
        Valid lengths for each sequence in the batch.
    blank_id : int, optional
        Blank token ID for CTC, by default 0.
    beam_width : int, optional
        Number of beams to keep at each step, by default 10.

    Returns
    -------
    List[List[int]]
        List of decoded token ID sequences (best hypothesis for each
        sample in batch).
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    batch_size = logits.size(0)
    vocab_size = logits.size(2)

    decoded_sequences = []

    for b in range(batch_size):
        seq_len = int(logit_lens[b].item())
        sample_log_probs = log_probs[b, :seq_len, :]  # (time, vocab)

        # Initialize beams: (sequence, score, last_token)
        # last_token is used to handle CTC duplicate merging
        # Use -1 to indicate no previous token
        beams = [BeamEntry(sequence=(), score=0.0, last_token=-1)]

        for t in range(seq_len):
            frame_log_probs = sample_log_probs[t]  # (vocab,)
            new_beams: Dict[Tuple[int, ...], BeamEntry] = {}

            for beam in beams:
                # Case 1: Emit blank (sequence stays the same)
                blank_score = beam.score + frame_log_probs[blank_id].item()
                key = beam.sequence
                if key not in new_beams or blank_score > new_beams[key].score:
                    new_beams[key] = BeamEntry(
                        sequence=beam.sequence,
                        score=blank_score,
                        last_token=-1  # Reset last token after blank
                    )

                # Case 2: Emit non-blank tokens
                for token in range(vocab_size):
                    if token == blank_id:
                        continue

                    token_score = beam.score + frame_log_probs[token].item()

                    if token == beam.last_token:
                        # Same as last token without blank in between
                        # -> merge (don't extend sequence)
                        new_seq = beam.sequence
                    else:
                        # Different token or blank was emitted before
                        # -> extend sequence
                        new_seq = beam.sequence + (token,)

                    key = new_seq
                    if key not in new_beams or token_score > new_beams[key].score:
                        new_beams[key] = BeamEntry(
                            sequence=new_seq,
                            score=token_score,
                            last_token=token
                        )

            # Prune to top beam_width beams
            beams = heapq.nsmallest(
                beam_width,
                new_beams.values()
            )

        # Get best beam
        if beams:
            best_beam = max(beams, key=lambda x: x.score)
            decoded_sequences.append(list(best_beam.sequence))
        else:
            decoded_sequences.append([])

    return decoded_sequences
