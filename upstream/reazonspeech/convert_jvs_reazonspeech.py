"""
Create speaker conversion mappings from ReazonSpeech to JVS speakers.
Maps all ReazonSpeech speakers to each JVS speaker separately.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import argparse
from pathlib import Path
import random
import re
from collections import defaultdict
import pickle


def extract_speaker_id_jvs(file_path):
    """
    Extract speaker ID from a JVS file path.

    Parameters
    ----------
    file_path : str
        Path to a JVS audio file.

    Returns
    -------
    str
        Speaker ID if path matches expected format, None otherwise.
    """
    # Pattern to match: <jvs_root>/jvs<3digit_id>/<subset>/wav24kHz16bit/<utterance_id>.wav
    pattern = r'(jvs\d{3})/[^/]+/wav24kHz16bit/[^/]+\.wav'
    match = re.search(pattern, file_path)

    if match:
        return match.group(1)
    return None


def extract_speaker_id_reazonspeech(file_path):
    """
    Extract speaker ID from a ReazonSpeech file path.

    Parameters
    ----------
    file_path : str
        Path to a ReazonSpeech audio file.

    Returns
    -------
    str
        Speaker ID (filename without extension) if path matches expected
        format, None otherwise.
    """
    # Pattern to match: <path>/<split>/<utterance_id>.flac
    pattern = (r'(?:train-clean-100|train-clean-360|dev-clean|dev-other)/'
               r'([^/]+)\.flac')
    match = re.search(pattern, file_path)

    if match:
        return match.group(1)
    return None


def get_speakers_from_input_file(input_file):
    """
    Extract speakers from input file.

    Parameters
    ----------
    input_file : Path
        Path to input text file with audio file paths.

    Returns
    -------
    dict
        Dictionary mapping speaker IDs to their file lines.
    """
    speaker_lines = defaultdict(list)

    with open(input_file, 'r') as f:
        for line in f:
            line = line.strip()
            # Support all LibriSpeech splits (for ReazonSpeech)
            if any(
                    split in line for split in [
                        'train-clean-100',
                        'train-clean-360',
                        'dev-clean',
                        'dev-other'
                    ]
            ):
                speaker_id = extract_speaker_id_reazonspeech(line)
                if speaker_id:
                    speaker_lines[speaker_id].append(line)
            # Support JVS format
            elif 'wav24kHz16bit' in line and '.wav' in line:
                speaker_id = extract_speaker_id_jvs(line)
                if speaker_id:
                    speaker_lines[speaker_id].append(line)

    return speaker_lines


def get_valid_speakers_from_dict(speaker_dict):
    """
    Extract all speakers from dictionary.

    Parameters
    ----------
    speaker_dict : dict
        Speaker dictionary containing speaker embeddings.

    Returns
    -------
    list
        Sorted list of speaker IDs from dictionary.
    """
    train_data = speaker_dict.get("train", {})
    return sorted(train_data.keys())


def filter_speakers_by_dict(available_speakers, speaker_dict):
    """
    Filter speakers to only include those present in dictionary.

    Parameters
    ----------
    available_speakers : set
        Set of available speaker IDs.
    speaker_dict : dict
        Speaker dictionary.

    Returns
    -------
    list
        Sorted list of filtered speaker IDs.
    """
    dict_speakers = set(get_valid_speakers_from_dict(speaker_dict))
    filtered_speakers = available_speakers.intersection(dict_speakers)
    return sorted(filtered_speakers)


def create_jvs_to_reazonspeech_mappings(reazonspeech_speakers, jvs_speakers,
                                        source_dict, target_dict, output_dir):
    """
    Create separate mapping files for each JVS speaker.
    Each file maps all ReazonSpeech speakers to one specific JVS speaker.

    Parameters
    ----------
    reazonspeech_speakers : list
        List of ReazonSpeech speaker IDs.
    jvs_speakers : list
        List of JVS speaker IDs.
    source_dict : dict
        ReazonSpeech speaker dictionary.
    target_dict : dict
        JVS speaker dictionary.
    output_dir : Path
        Base directory for output files.

    Returns
    -------
    dict
        Dictionary mapping JVS speakers to their output directories.
    """
    target_data = target_dict.get("train", {})

    # Filter target data to only include valid JVS speakers
    valid_target_data = {spk_id: data for spk_id, data in target_data.items()
                         if spk_id in jvs_speakers}

    if not valid_target_data or not reazonspeech_speakers:
        return {}

    jvs_directories = {}

    # Create directory and dict file for each JVS speaker
    for jvs_speaker_id in sorted(valid_target_data.keys()):
        # Create directory for this JVS speaker
        jvs_dir = output_dir / jvs_speaker_id
        jvs_dir.mkdir(parents=True, exist_ok=True)

        # Create output dict where all ReazonSpeech speakers map to this JVS speaker
        jvs_value = valid_target_data[jvs_speaker_id]
        output_dict = {
            "train": {reazonspeech_id: jvs_value
                      for reazonspeech_id in reazonspeech_speakers},
            "valid": {}
        }

        # Save the dictionary file
        dict_filename = f"spk2info_{jvs_speaker_id}.dict"
        dict_path = jvs_dir / dict_filename
        with open(dict_path, "wb") as f:
            pickle.dump(output_dict, f)

        # Save mapping table for this JVS speaker
        mapping_table_path = jvs_dir / "mapping_table.txt"
        with open(mapping_table_path, "w") as f:
            f.write("Source_Speaker_ID\tTarget_Speaker_ID\n")
            for reazonspeech_id in reazonspeech_speakers:
                f.write(f"{reazonspeech_id}\t{jvs_speaker_id}\n")

        jvs_directories[jvs_speaker_id] = {
            'directory': jvs_dir,
            'dict_file': dict_path,
            'mapping_table': mapping_table_path
        }

        print(f"Created {dict_path}")
        print(f"Created {mapping_table_path}")

    return jvs_directories


def main(args):
    """
    Main function to process the input files and generate the output.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.
    """
    # Set random seed at the very beginning
    random.seed(args.seed)

    # Load dictionaries
    with open(args.source_dict, "rb") as f:
        source_dict = pickle.load(f)  # ReazonSpeech dict
    with open(args.target_dict, "rb") as f:
        target_dict = pickle.load(f)  # JVS dict

    # Get ReazonSpeech speakers from input file
    reazonspeech_speaker_lines = get_speakers_from_input_file(
        args.reazonspeech_txt)
    available_reazonspeech_speakers = set(reazonspeech_speaker_lines.keys())
    print(
        f"Found {len(available_reazonspeech_speakers)} speakers in ReazonSpeech file")

    # Filter ReazonSpeech speakers based on source dictionary
    filtered_reazonspeech_speakers = filter_speakers_by_dict(
        available_reazonspeech_speakers, source_dict)
    print(f"Found {len(filtered_reazonspeech_speakers)} valid ReazonSpeech speakers "
          f"in source dictionary")

    # Get JVS speakers from JVS file
    jvs_speaker_lines = get_speakers_from_input_file(args.jvs_txt)
    available_jvs_speakers = set(jvs_speaker_lines.keys())
    print(f"Found {len(available_jvs_speakers)} speakers in JVS file")

    # Filter JVS speakers based on target dictionary
    filtered_jvs_speakers = filter_speakers_by_dict(
        available_jvs_speakers, target_dict)
    print(f"Found {len(filtered_jvs_speakers)} valid JVS speakers "
          f"in target dictionary")

    if not filtered_reazonspeech_speakers:
        print("Error: No valid ReazonSpeech speakers found")
        return

    if not filtered_jvs_speakers:
        print("Error: No valid JVS speakers found")
        return

    total_utterances = sum(len(reazonspeech_speaker_lines[spk])
                           for spk in filtered_reazonspeech_speakers)
    print(f"Selected {len(filtered_reazonspeech_speakers)} ReazonSpeech speakers "
          f"with a total of {total_utterances} utterances.")

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create mappings: each JVS speaker gets all ReazonSpeech speakers mapped to it
    jvs_directories = create_jvs_to_reazonspeech_mappings(
        filtered_reazonspeech_speakers, filtered_jvs_speakers,
        source_dict, target_dict, output_dir)

    print(f"\nCreated {len(jvs_directories)} JVS speaker directories")
    print(f"Each directory contains a dictionary mapping all {len(filtered_reazonspeech_speakers)} "
          f"ReazonSpeech speakers to that JVS speaker")

    # Create summary information
    summary_path = output_dir / "conversion_summary.txt"
    with open(summary_path, "w") as f:
        f.write("JVS-ReazonSpeech Conversion Summary\n")
        f.write("=" * 40 + "\n\n")
        f.write(
            f"ReazonSpeech speakers: {len(filtered_reazonspeech_speakers)}\n")
        f.write(f"JVS speakers: {len(filtered_jvs_speakers)}\n")
        f.write(f"Total utterances: {total_utterances}\n\n")
        f.write("JVS Speaker Directories:\n")
        for jvs_id in sorted(jvs_directories.keys()):
            f.write(f"  {jvs_id}/\n")
            f.write(f"    └── spk2info_{jvs_id}.dict\n")
        f.write(
            "\nEach dictionary maps all ReazonSpeech speakers to the corresponding JVS speaker.\n")

    print(f"Summary written to {summary_path}")
    print("\nOutput structure:")
    for jvs_id in sorted(jvs_directories.keys()):
        print(f"  {args.output}/{jvs_id}/")
        print(f"    └── spk2info_{jvs_id}.dict")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Create speaker conversion mappings from ReazonSpeech to JVS speakers. "
        "Maps all ReazonSpeech speakers to each JVS speaker separately.",
    )
    parser.add_argument('--reazonspeech_txt', type=Path, required=True,
                        help='Path to ReazonSpeech text file with audio file paths')
    parser.add_argument('--jvs_txt', type=Path, required=True,
                        help='Path to JVS text file with audio file paths')
    parser.add_argument('--source_dict', type=Path, required=True,
                        help='Path to ReazonSpeech speaker dictionary file')
    parser.add_argument('--target_dict', type=Path, required=True,
                        help='Path to JVS speaker dictionary file')
    parser.add_argument('--output', type=Path, required=True,
                        help='Path to output directory for JVS speaker mappings')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')

    args = parser.parse_args()

    main(args)
