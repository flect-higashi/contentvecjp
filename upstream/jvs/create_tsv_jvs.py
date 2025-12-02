"""
Create TSV manifest files for JVS corpus dataset.
Generates train.tsv and valid.tsv with random speaker split (2 male + 2 female for validation).

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import argparse
import pathlib
import librosa
import random


def parse_gender_info(jvs_root):
    """
    Parse gender_f0range.txt to get speaker gender information.

    Parameters
    ----------
    jvs_root : Path
        Root directory of JVS corpus

    Returns
    -------
    dict
        Dictionary mapping speaker_id to gender ('M' or 'F')
    """
    gender_file = jvs_root / "gender_f0range.txt"
    speaker_gender = {}

    if not gender_file.exists():
        raise FileNotFoundError(f"Gender info file not found: {gender_file}")

    with open(gender_file, 'r') as f:
        # Skip header line
        next(f)
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                if len(parts) >= 2:
                    speaker_id = parts[0]
                    gender = parts[1]
                    speaker_gender[speaker_id] = gender

    return speaker_gender


def select_validation_speakers(speaker_gender, seed=42):
    """
    Select 2 male and 2 female speakers for validation.

    Parameters
    ----------
    speaker_gender : dict
        Dictionary mapping speaker_id to gender
    seed : int
        Random seed for reproducible selection

    Returns
    -------
    tuple
        (validation_speakers, training_speakers) lists
    """
    random.seed(seed)

    male_speakers = [spk for spk,
                     gender in speaker_gender.items() if gender == 'M']
    female_speakers = [spk for spk,
                       gender in speaker_gender.items() if gender == 'F']

    # Randomly select 2 male and 2 female speakers for validation
    valid_male = random.sample(male_speakers, min(2, len(male_speakers)))
    valid_female = random.sample(female_speakers, min(2, len(female_speakers)))

    validation_speakers = valid_male + valid_female
    training_speakers = [
        spk for spk in speaker_gender.keys() if spk not in validation_speakers]

    print("Selected validation speakers:")
    print(f"  Male: {valid_male}")
    print(f"  Female: {valid_female}")
    print(f"Training speakers: {len(training_speakers)} speakers")

    return validation_speakers, training_speakers


def generate_manifest_tsv(jvs_root, speaker_list, output_path):
    """
    Generate TSV manifest file for specified speakers.

    Parameters
    ----------
    jvs_root : Path
        Root directory of JVS corpus
    speaker_list : list
        List of speaker IDs to include
    output_path : Path
        Output path for the TSV file
    """
    files_with_frames = []
    total_files = 0
    found_speakers = []

    # Voice subsets to include (you can modify this list as needed)
    voice_subsets = ["falset10", "nonpara30", "parallel100", "whisper10"]

    for speaker_id in speaker_list:
        speaker_dir = jvs_root / speaker_id

        if not speaker_dir.exists():
            print(f"Warning: Speaker directory not found: {speaker_dir}")
            continue

        found_speakers.append(speaker_id)
        speaker_files = 0

        # Iterate through voice subsets for this speaker
        for subset in voice_subsets:
            subset_dir = speaker_dir / subset / "wav24kHz16bit"

            if not subset_dir.exists():
                continue

            # Find all .wav files in this subset
            for wav_file in subset_dir.glob("*.wav"):
                try:
                    rel_path = wav_file.relative_to(jvs_root)
                    # Get number of audio frames (samples)
                    duration = librosa.get_duration(path=str(wav_file))
                    sample_rate = librosa.get_samplerate(str(wav_file))
                    num_frames = int(duration * sample_rate)
                    files_with_frames.append((str(rel_path), num_frames))
                    speaker_files += 1
                    total_files += 1
                except Exception as e:
                    print(f"Warning: Error processing {wav_file}: {e}")
                    continue

        print(f"Found {speaker_files} files for speaker {speaker_id}")

    # Sort by path for consistency
    files_with_frames.sort(key=lambda x: x[0])

    # Write TSV file
    with open(output_path, 'w') as f:
        f.write(f"{jvs_root}\n")
        for rel_path, frames in files_with_frames:
            f.write(f"{rel_path}\t{frames}\n")

    print(
        f"Generated manifest with {total_files} files from {len(found_speakers)} speakers: {output_path}")


def main():
    """Main function to generate train and valid TSV files for JVS corpus."""
    parser = argparse.ArgumentParser(
        description="Create TSV manifest files for JVS corpus dataset"
    )
    parser.add_argument(
        "--jvs_root",
        type=pathlib.Path,
        required=True,
        help="Root directory of JVS corpus (e.g., jvs_ver1)"
    )
    parser.add_argument(
        "--outdir",
        type=pathlib.Path,
        required=True,
        help="Output directory for TSV files"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for speaker selection (default: 42)"
    )

    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Verify JVS root exists
    if not args.jvs_root.exists():
        print(f"Error: JVS root directory not found: {args.jvs_root}")
        return

    print(f"Processing JVS corpus from: {args.jvs_root}")
    print(f"Output directory: {args.outdir}")
    print()

    try:
        # Parse speaker gender information
        print("Parsing speaker gender information...")
        speaker_gender = parse_gender_info(args.jvs_root)
        print(f"Found {len(speaker_gender)} speakers")

        # Count male and female speakers
        male_count = sum(
            1 for gender in speaker_gender.values() if gender == 'M')
        female_count = sum(
            1 for gender in speaker_gender.values() if gender == 'F')
        print(f"  Male speakers: {male_count}")
        print(f"  Female speakers: {female_count}")
        print()

        # Select validation and training speakers
        print("Selecting speakers for validation and training...")
        validation_speakers, training_speakers = select_validation_speakers(
            speaker_gender, seed=args.seed
        )
        print()

        # Generate training manifest
        print("Creating training manifest...")
        generate_manifest_tsv(
            args.jvs_root,
            training_speakers,
            args.outdir / "train.tsv"
        )
        print()

        # Generate validation manifest
        print("Creating validation manifest...")
        generate_manifest_tsv(
            args.jvs_root,
            validation_speakers,
            args.outdir / "valid.tsv"
        )
        print()

        print("TSV generation complete!")

    except Exception as e:
        print(f"Error: {e}")
        return


if __name__ == "__main__":
    main()
