"""
Parses ReazonSpeech dataset to:
(a) randomly select 50 hours from train-clean-100 and another 50 hours from train-clean-360 + train-other-500 for training
(b) randomly select half of files from dev-clean and dev-other for validation
Saves TSV manifests for selected audio files.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import argparse
import random
import pathlib
import json
import librosa


def scan_librispeech(dataset_root, subset_names):
    """
    Scan ReazonSpeech dataset structure and collect audio files.

    Parameters
    ----------
    dataset_root : Path
        Root directory of ReazonSpeech dataset
    subset_names : list
        List of subset names to scan

    Returns
    -------
    dict
        Dictionary mapping subset name to list of audio file paths
    """
    subsets = {}

    for subset_name in subset_names:
        subset_dir = dataset_root / subset_name
        if not subset_dir.exists():
            print(f"Warning: Subset directory not found: {subset_dir}")
            continue

        audio_files = []
        # ReazonSpeech structure: subset/*.flac (flat structure)
        for flac_file in subset_dir.glob("*.flac"):
            audio_files.append(flac_file)

        if audio_files:
            subsets[subset_name] = sorted(audio_files)
            print(f"Found {len(audio_files)} files in {subset_name}")

    return subsets


def get_audio_duration_and_frames(audio_path):
    """
    Get duration and frame count for audio file.

    Parameters
    ----------
    audio_path : Path
        Path to audio file

    Returns
    -------
    tuple
        (duration_seconds, num_frames)
    """
    try:
        duration = librosa.get_duration(path=str(audio_path))
        sample_rate = librosa.get_samplerate(str(audio_path))
        num_frames = int(duration * sample_rate)
        return duration, num_frames
    except Exception as e:
        print(f"Warning: Could not process {audio_path}: {e}")
        return 0.0, 0


def select_files_by_duration(audio_files, target_hours, seed=1337):
    """
    Select audio files to reach approximately target_hours of duration.

    Parameters
    ----------
    audio_files : list
        List of audio file paths
    target_hours : float
        Target duration in hours
    seed : int
        Random seed for reproducible selection

    Returns
    -------
    list
        Selected audio files
    """
    random.seed(seed)

    # Get duration for each file
    files_with_duration = []
    total_duration = 0.0

    for audio_file in audio_files:
        duration, _ = get_audio_duration_and_frames(audio_file)
        if duration > 0:
            files_with_duration.append((audio_file, duration))
            total_duration += duration

    if not files_with_duration:
        return []

    target_duration = target_hours * 3600  # Convert hours to seconds

    # Shuffle and select files until we reach target duration
    shuffled_files = files_with_duration.copy()
    random.shuffle(shuffled_files)

    selected_files = []
    selected_duration = 0.0

    for audio_file, duration in shuffled_files:
        selected_files.append(audio_file)
        selected_duration += duration
        if selected_duration >= target_duration:
            break

    print(f"Selected {len(selected_files)} files with {selected_duration/3600:.2f}h "
          f"from {len(files_with_duration)} available files")

    return selected_files


def select_half_files(audio_files, seed=1337):
    """
    Select half of the audio files randomly.

    Parameters
    ----------
    audio_files : list
        List of audio file paths
    seed : int
        Random seed for reproducible selection

    Returns
    -------
    list
        Selected audio files (half of input)
    """
    random.seed(seed)

    shuffled_files = audio_files.copy()
    random.shuffle(shuffled_files)

    half_count = len(shuffled_files) // 2
    selected_files = shuffled_files[:half_count]

    print(
        f"Selected {len(selected_files)} files from {len(audio_files)} available files")

    return selected_files


def generate_manifest_tsv(dataset_root, audio_files, output_path):
    """
    Generate TSV manifest file for selected audio files.

    Parameters
    ----------
    dataset_root : Path
        Root directory of ReazonSpeech dataset
    audio_files : list
        List of selected audio file paths
    output_path : Path
        Output path for the TSV file
    """
    files_with_frames = []

    for audio_file in audio_files:
        rel_path = audio_file.relative_to(dataset_root)
        duration, num_frames = get_audio_duration_and_frames(audio_file)
        if num_frames > 0:
            files_with_frames.append((str(rel_path), num_frames))

    # Sort by path for consistency
    files_with_frames.sort(key=lambda x: x[0])

    with open(output_path, 'w') as f:
        f.write(f"{dataset_root}\n")
        for rel_path, frames in files_with_frames:
            f.write(f"{rel_path}\t{frames}\n")

    print(f"Generated manifest with {len(files_with_frames)} files: "
          f"{output_path}")


def main():
    ap = argparse.ArgumentParser(
        usage="python select_speakers.py --i /path/to/reazonspeech --o /path/to/output/tsv")
    ap.add_argument("--audio_root", type=pathlib.Path, required=True,
                    help="Root directory of ReazonSpeech dataset",
                    )
    ap.add_argument("--outdir", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    # Define subsets to scan
    train_subsets = ["train-clean-100", "train-clean-360", "train-other-500"]
    dev_subsets = ["dev-clean", "dev-other"]
    all_subsets = train_subsets + dev_subsets

    print("Start processing...")
    # Scan ReazonSpeech dataset
    subsets = scan_librispeech(args.audio_root, all_subsets)

    if not subsets:
        raise ValueError(f"No subsets found in {args.audio_root}")

    # Select training files: 50 hours from train-clean-100
    training_files = []
    if "train-clean-100" in subsets:
        selected = select_files_by_duration(
            subsets["train-clean-100"], target_hours=50.0, seed=args.seed)
        training_files.extend(selected)
        print(f"Added {len(selected)} files from train-clean-100")

    # Select another 50 hours from train-clean-360 and train-other-500 combined
    combined_files = []
    for subset_name in ["train-clean-360", "train-other-500"]:
        if subset_name in subsets:
            combined_files.extend(subsets[subset_name])
            print(f"Found {len(subsets[subset_name])} files in {subset_name}")

    if combined_files:
        selected = select_files_by_duration(
            combined_files, target_hours=50.0, seed=args.seed)
        training_files.extend(selected)
        print(
            f"Added {len(selected)} files from train-clean-360 + train-other-500")

    # Select validation files: half from each dev subset
    validation_files = []
    for subset_name in dev_subsets:
        if subset_name in subsets:
            selected = select_half_files(subsets[subset_name], seed=args.seed)
            validation_files.extend(selected)
            print(f"Added {len(selected)} files from {subset_name}")

    print(f"Total training files: {len(training_files)}")
    print(f"Total validation files: {len(validation_files)}")

    # Generate TSV manifests
    if training_files:
        generate_manifest_tsv(args.audio_root, training_files,
                              args.outdir / "train_pre.tsv")

    if validation_files:
        generate_manifest_tsv(args.audio_root, validation_files,
                              args.outdir / "valid_pre.tsv")

    # Save summary as JSON for reference
    summary = {
        "dataset": "ReazonSpeech",
        "train_subsets": train_subsets,
        "dev_subsets": dev_subsets,
        "training_files_count": len(training_files),
        "validation_files_count": len(validation_files),
        "selection_criteria": {
            "training": "50 hours from train-clean-100, plus 50 hours from train-clean-360 + train-other-500 combined",
            "validation": "half of files from dev-clean and dev-other"
        }
    }

    with open(args.outdir / "selected_audios.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved dataset summary:", args.outdir / "selected_audios.json")


if __name__ == "__main__":
    main()
