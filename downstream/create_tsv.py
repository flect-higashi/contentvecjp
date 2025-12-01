"""
Create TSV manifest files for JSUT corpus for downstream tasks.

Copyright (c) 2025 Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import argparse
import pathlib
import random
from typing import Dict, List, Tuple


def build_global_transcript_index(
    jsut_root: pathlib.Path,
    subsets: List[str]
) -> Dict[str, str]:
    """
    Build a global index of all transcripts across all subsets.

    Parameters
    ----------
    jsut_root : Path
        Root directory of JSUT corpus
    subsets : list
        List of subsets to index

    Returns
    -------
    dict
        Dictionary mapping utterance_id to transcript text
    """
    global_transcripts = {}

    print("Building global transcript index...")
    for subset in subsets:
        subset_dir = jsut_root / subset
        if not subset_dir.exists():
            continue

        transcript_file = subset_dir / "transcript_utf8.txt"
        if not transcript_file.exists():
            continue

        with open(transcript_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and ':' in line:
                    utt_id, text = line.split(':', 1)
                    utt_id = utt_id.strip()
                    text = text.strip()
                    if utt_id not in global_transcripts:
                        global_transcripts[utt_id] = text

    print(f"Indexed {len(global_transcripts)} unique transcripts")
    return global_transcripts


def read_transcripts(transcript_file: pathlib.Path) -> Dict[str, str]:
    """
    Read transcripts from transcript_utf8.txt file.

    Parameters
    ----------
    transcript_file : Path
        Path to transcript_utf8.txt file

    Returns
    -------
    dict
        Dictionary mapping utterance_id to transcript text
    """
    transcripts = {}
    if not transcript_file.exists():
        return transcripts

    with open(transcript_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and ':' in line:
                utt_id, text = line.split(':', 1)
                transcripts[utt_id.strip()] = text.strip()

    return transcripts


def split_utterances(
    all_utterances: List[Tuple[str, str]],
    train_ratio: float = 0.9,
    valid_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Randomly split utterances into train, valid, and test sets.

    Parameters
    ----------
    all_utterances : list
        List of tuples (relative_path, transcript)
    train_ratio : float
        Ratio of utterances for training
    valid_ratio : float
        Ratio of utterances for validation
    test_ratio : float
        Ratio of utterances for testing
    seed : int
        Random seed for reproducibility

    Returns
    -------
    tuple
        (train_utterances, valid_utterances, test_utterances)
    """
    random.seed(seed)

    if abs(train_ratio + valid_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Ratios must sum to 1.0, got {train_ratio + valid_ratio + test_ratio}"
        )

    # Shuffle utterances
    shuffled = all_utterances.copy()
    random.shuffle(shuffled)

    # Calculate split indices
    total = len(shuffled)
    train_end = int(total * train_ratio)
    valid_end = train_end + int(total * valid_ratio)

    # Split
    train_utterances = shuffled[:train_end]
    valid_utterances = shuffled[train_end:valid_end]
    test_utterances = shuffled[valid_end:]

    return train_utterances, valid_utterances, test_utterances


def collect_audio_files(
    jsut_root: pathlib.Path,
    subsets: List[str] = None,
    global_transcripts: Dict[str, str] = None
) -> List[Tuple[str, str]]:
    """
    Collect audio files with transcripts for specified subsets.

    Parameters
    ----------
    jsut_root : Path
        Root directory of JSUT corpus
    subsets : list, optional
        List of subsets to include. If None, includes all.
    global_transcripts : dict, optional
        Global transcript index for fallback lookup

    Returns
    -------
    list
        List of tuples (relative_path, transcript)
    """
    if subsets is None:
        subsets = [
            "basic5000",
            "countersuffix26",
            "loanword128",
            "onomatopee300",
            "precedent130",
            "travel1000",
            "utparaphrase512",
            "voiceactress100"
        ]

    audio_data = []
    skipped_files = []
    total_audio_files = 0

    for subset in subsets:
        subset_dir = jsut_root / subset
        wav_dir = subset_dir / "wav"
        transcript_file = subset_dir / "transcript_utf8.txt"

        if not wav_dir.exists():
            print(f"Warning: Wav directory not found: {wav_dir}")
            continue

        # Read transcripts for this subset
        local_transcripts = read_transcripts(transcript_file)

        # Process audio files
        for audio_file in sorted(wav_dir.glob("*.wav")):
            total_audio_files += 1

            # Get utterance ID from filename (without extension)
            utt_id = audio_file.stem

            # Try to get transcript from local file first
            transcript = local_transcripts.get(utt_id)

            # If not found locally, search in global index
            if not transcript and global_transcripts:
                transcript = global_transcripts.get(utt_id)
                if transcript:
                    print(f"Found transcript for {utt_id} in global index")

            # Skip file if no transcript found
            if not transcript:
                skipped_files.append(str(audio_file))
                continue

            # Get relative path from root
            rel_path = audio_file.relative_to(jsut_root)

            audio_data.append((str(rel_path), transcript))

    if skipped_files:
        print(
            f"Skipped {len(skipped_files)}/"
            f"{total_audio_files} files without transcripts:"
        )
        for path in skipped_files[:10]:
            print(f"  - {path}")
        if len(skipped_files) > 10:
            print(f"  ... and {len(skipped_files) - 10} more")

    return audio_data


def write_tsv(
    output_path: pathlib.Path,
    jsut_root: pathlib.Path,
    audio_data: List[Tuple[str, str]],
):
    """
    Write TSV manifest file.

    Parameters
    ----------
    output_path : Path
        Output TSV file path
    jsut_root : Path
        Root directory path (written as first line)
    audio_data : list
        List of tuples (relative_path, transcript)
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        # Write root path as first line
        f.write(f"{jsut_root}\n")

        # Write audio data
        for rel_path, transcript in audio_data:
            # Tab-separated: path, transcript
            f.write(f"{rel_path}\t{transcript}\n")

    print(f"Written {len(audio_data)} entries to {output_path}")


def main():
    """Main function to generate train, valid, and test TSV files."""
    parser = argparse.ArgumentParser(
        description="Create TSV manifest files for JSUT corpus (downstream tasks)"
    )
    parser.add_argument(
        "--jsut_root",
        type=pathlib.Path,
        required=True,
        help="Root directory of JSUT corpus"
    )
    parser.add_argument(
        "--outdir",
        type=pathlib.Path,
        required=True,
        help="Output directory for TSV files"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Ratio of utterances for training (default: 0.9)"
    )
    parser.add_argument(
        "--valid_ratio",
        type=float,
        default=0.05,
        help="Ratio of utterances for validation (default: 0.05)"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.05,
        help="Ratio of utterances for testing (default: 0.05)"
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=[
            "basic5000",
            "countersuffix26",
            "loanword128",
            "onomatopee300",
            "precedent130",
            "travel1000",
            "utparaphrase512",
            "voiceactress100"
        ],
        help="Subsets to include (default: all)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for utterance split (default: 42)"
    )

    args = parser.parse_args()

    # Create output directory
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Verify JSUT root exists
    if not args.jsut_root.exists():
        raise FileNotFoundError(
            f"JSUT root directory not found: {args.jsut_root}")

    print(f"Processing JSUT corpus from: {args.jsut_root}")
    print(f"Output directory: {args.outdir}")
    print(f"Subsets: {args.subsets}")
    print()

    # Find available subsets
    available_subsets = []
    for subset in args.subsets:
        subset_dir = args.jsut_root / subset
        if subset_dir.exists():
            available_subsets.append(subset)
        else:
            print(f"Warning: Subset not found: {subset}")

    print(f"Found {len(available_subsets)} subsets: {available_subsets}")
    print()

    # Build global transcript index for fallback lookup
    global_transcripts = build_global_transcript_index(
        args.jsut_root, available_subsets)
    print()

    # Collect all audio files
    print("Collecting audio files...")
    all_utterances = collect_audio_files(
        args.jsut_root, available_subsets, global_transcripts)
    print(f"Found {len(all_utterances)} utterances total")
    print()

    # Split utterances
    print("Splitting utterances...")
    train_data, valid_data, test_data = split_utterances(
        all_utterances,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )

    print(f"Training utterances: {len(train_data)}")
    print(f"Validation utterances: {len(valid_data)}")
    print(f"Test utterances: {len(test_data)}")
    print()

    # Write TSV files
    print("Writing TSV files...")
    write_tsv(
        args.outdir / "train.tsv", args.jsut_root, train_data)
    write_tsv(
        args.outdir / "valid.tsv", args.jsut_root, valid_data)
    write_tsv(
        args.outdir / "test.tsv", args.jsut_root, test_data)
    print()

    # Summary
    print("=" * 60)
    print("Summary:")
    print(f"  Train: {len(train_data)} utterances")
    print(f"  Valid: {len(valid_data)} utterances")
    print(f"  Test:  {len(test_data)} utterances")
    print(
        f"  Total: {len(train_data) + len(valid_data) + len(test_data)} utterances")
    print("=" * 60)


if __name__ == "__main__":
    main()
