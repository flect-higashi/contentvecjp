"""
Create TSV manifest files for ReazonSpeech dataset.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import argparse
import pathlib
import librosa


def generate_manifest_tsv(reazonspeech_root, subsets, output_path):
    """
    Generate TSV manifest file for specified subsets.

    Parameters
    ----------
    reazonspeech_root : Path
        Root directory of ReazonSpeech dataset
    subsets : list
        List of subset names to include
    output_path : Path
        Output path for the TSV file
    """
    files_with_frames = []
    total_files = 0
    found_subsets = []

    for subset in subsets:
        subset_dir = reazonspeech_root / subset

        if not subset_dir.exists():
            print(f"Warning: Subset directory not found: {subset_dir}")
            continue

        found_subsets.append(subset)
        subset_files = 0

        # Find all .flac files in this chapter
        for flac_file in subset_dir.glob("*.flac"):
            try:
                rel_path = flac_file.relative_to(reazonspeech_root)
                # Get number of audio frames (samples)
                duration = librosa.get_duration(path=str(flac_file))
                sample_rate = librosa.get_samplerate(str(flac_file))
                num_frames = int(duration * sample_rate)
                files_with_frames.append((str(rel_path), num_frames))
                subset_files += 1
                total_files += 1
            except Exception as e:
                print(f"Warning: Error processing {flac_file}: {e}")
                continue

        print(f"Found {subset_files} files in {subset}")

    # Sort by path for consistency
    files_with_frames.sort(key=lambda x: x[0])

    # Write TSV file
    with open(output_path, 'w') as f:
        f.write(f"{reazonspeech_root}\n")
        for rel_path, frames in files_with_frames:
            f.write(f"{rel_path}\t{frames}\n")

    print(f"Generated manifest with {total_files} files from subsets "
          f"{found_subsets}: {output_path}")


def main():
    """Main function to generate train and valid TSV files."""
    parser = argparse.ArgumentParser(
        description="Create TSV manifest files for ReazonSpeech dataset"
    )
    parser.add_argument(
        "--reazonspeech_root",
        type=pathlib.Path,
        required=True,
        help="Root directory of ReazonSpeech dataset"
    )
    parser.add_argument(
        "--outdir",
        type=pathlib.Path,
        required=True,
        help="Output directory for TSV files"
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Verify ReazonSpeech root exists
    if not args.reazonspeech_root.exists():
        print(f"Error: ReazonSpeech root directory not found: "
              f"{args.reazonspeech_root}")
        return

    # Define training and validation subsets
    train_subsets = [
        "train-clean-100",
        "train-clean-360",
        "train-other-500"
    ]

    valid_subsets = [
        "dev-clean",
        "dev-other"
    ]

    print(f"Processing ReazonSpeech dataset from: {args.reazonspeech_root}")
    print(f"Output directory: {args.outdir}")
    print()

    # Generate training manifest
    print("Creating training manifest...")
    generate_manifest_tsv(
        args.reazonspeech_root,
        train_subsets,
        args.outdir / "train.tsv"
    )
    print()

    # Generate validation manifest
    print("Creating validation manifest...")
    generate_manifest_tsv(
        args.reazonspeech_root,
        valid_subsets,
        args.outdir / "valid.tsv"
    )
    print()

    print("TSV generation complete!")


if __name__ == "__main__":
    main()
