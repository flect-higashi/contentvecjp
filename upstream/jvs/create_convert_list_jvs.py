"""
Create speaker conversion mappings from JVS corpus.
Selects random speakers from JVS and maps them to target speakers
based on the provided speaker dictionaries.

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
import os


def extract_speaker_id(file_path):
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
            # Check if line contains JVS path structure
            if 'wav24kHz16bit' in line and '.wav' in line:
                speaker_id = extract_speaker_id(line)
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


def determine_conversion_mode(source_speakers, target_speakers):
    """
    Determine conversion mode based on speaker set sizes.

    Parameters
    ----------
    source_speakers : list
        List of available source speaker IDs.
    target_speakers : list
        List of available target speaker IDs.

    Returns
    -------
    str
        Conversion mode: 'many_to_few' or 'few_to_many'.
    """
    if len(source_speakers) >= len(target_speakers):
        return 'many_to_few'
    else:
        return 'few_to_many'


def create_many_to_few_mapping(
    selected_speakers, target_dict, target_speakers
):
    """
    Create mapping from many source speakers to fewer target speakers.
    Each target speaker is used, with remaining source speakers reusing
    target speakers.

    Parameters
    ----------
    selected_speakers : list
        List of selected source speaker IDs.
    target_dict : dict
        Target speaker dictionary.
    target_speakers : list
        List of valid target speaker IDs.

    Returns
    -------
    tuple
        (output_dict, speaker_mapping) where output_dict contains mappings
        and speaker_mapping tracks the assignments.
    """
    target_data = target_dict.get("train", {})

    # Filter target data to only include valid speakers
    valid_target_data = {
        spk_id: data for spk_id, data in target_data.items()
        if spk_id in target_speakers
    }

    # Sort for deterministic behavior
    target_speaker_ids = sorted(valid_target_data.keys())
    target_values = [
        valid_target_data[spk_id] for spk_id
        in target_speaker_ids
    ]

    if not target_values:
        return {}, {}

    # Assign all target values first, then reuse for remaining sources
    if len(target_values) <= len(selected_speakers):
        # Use all target values first, then randomly fill remaining
        assigned_indices = list(range(len(target_values)))
        remaining_positions = len(selected_speakers) - len(target_values)
        if remaining_positions > 0:
            additional_indices = random.choices(
                range(len(target_values)), k=remaining_positions)
            assigned_indices.extend(additional_indices)
    else:
        # More target values than source speakers
        assigned_indices = random.sample(
            range(len(target_values)), len(selected_speakers))

    output_dict = {"train": {}}
    speaker_mapping = {}

    for i, speaker_id in enumerate(selected_speakers):
        target_index = assigned_indices[i]
        output_dict["train"][speaker_id] = target_values[target_index]
        speaker_mapping[speaker_id] = target_speaker_ids[target_index]

    return output_dict, speaker_mapping


def create_few_to_many_mapping_per_target(
    selected_speakers, target_dict,
    target_speakers, output_base_dir
):
    """
    Create separate mapping files for each target speaker.
    Each file maps all input speakers to one specific target speaker.

    Parameters
    ----------
    selected_speakers : list
        List of selected source speaker IDs.
    target_dict : dict
        Target speaker dictionary.
    target_speakers : list
        List of valid target speaker IDs.
    output_base_dir : Path
        Base directory for output files.

    Returns
    -------
    dict
        Dictionary mapping target speakers to their output directories.
    """
    target_data = target_dict.get("train", {})

    # Filter target data to only include valid speakers
    valid_target_data = {
        spk_id: data for spk_id, data in target_data.items()
        if spk_id in target_speakers
    }

    # Sort for deterministic behavior
    target_speaker_ids = sorted(valid_target_data.keys())

    if not target_speaker_ids or not selected_speakers:
        return {}

    target_directories = {}

    # Create directory and dict file for each target speaker
    for target_speaker_id in target_speaker_ids:
        # Create directory for this target speaker
        target_dir = output_base_dir / target_speaker_id
        target_dir.mkdir(parents=True, exist_ok=True)

        # Create output dict where all input speakers map to this target
        target_value = valid_target_data[target_speaker_id]
        output_dict = {
            "train": {
                speaker_id: target_value
                for speaker_id in selected_speakers
            },
            "valid": {}
        }

        # Save the dictionary file
        dict_filename = f"spk2info_{target_speaker_id}.dict"
        dict_path = target_dir / dict_filename
        with open(dict_path, "wb") as f:
            pickle.dump(output_dict, f)

        # Save mapping table for this target speaker
        mapping_table_path = target_dir / "mapping_table.txt"
        with open(mapping_table_path, "w") as f:
            f.write("Source_Speaker_ID\tTarget_Speaker_ID\n")
            for source_id in selected_speakers:
                f.write(f"{source_id}\t{target_speaker_id}\n")

        target_directories[target_speaker_id] = {
            'directory': target_dir,
            'dict_file': dict_path,
            'mapping_table': mapping_table_path
        }

        print(f"Created {dict_path}")
        print(f"Created {mapping_table_path}")

    return target_directories


def main(args):
    """
    Main function to process the input file and generate the output file.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.
    """
    # Set random seed at the very beginning
    random.seed(args.seed)

    # Load dictionaries first
    with open(args.source_dict, "rb") as f:
        source_dict = pickle.load(f)
    with open(args.target_dict, "rb") as f:
        target_dict = pickle.load(f)

    # Get source speakers from input file
    source_speaker_lines = get_speakers_from_input_file(args.input_file)
    available_source_speakers = set(source_speaker_lines.keys())
    print(f"Found {len(available_source_speakers)} speakers in input file")

    # Filter source speakers based on source dictionary
    filtered_source_speakers = filter_speakers_by_dict(
        available_source_speakers, source_dict)
    print(
        f"Found {len(filtered_source_speakers)} valid source speakers "
        f"in source dictionary")

    # Get target speakers
    if args.dev_file:
        print(f"Using speakers from dev file: {args.dev_file}")
        target_speaker_lines = get_speakers_from_input_file(args.dev_file)
        available_target_speakers = set(target_speaker_lines.keys())
        # Filter target speakers based on target dictionary
        filtered_target_speakers = filter_speakers_by_dict(
            available_target_speakers, target_dict)
        print(f"Found {len(available_target_speakers)} speakers in dev file")
        print(
            f"Found {len(filtered_target_speakers)} valid target speakers "
            f"in target dictionary"
        )
    else:
        print("No dev file provided, using all speakers from target dict")
        filtered_target_speakers = get_valid_speakers_from_dict(target_dict)
        target_speaker_lines = defaultdict(list)
        print(
            f"Found {len(filtered_target_speakers)} speakers in target "
            f"dictionary"
        )

    # Select source speakers with deterministic ordering
    if len(filtered_source_speakers) < args.num_speakers:
        print(
            f"Warning: Only {len(filtered_source_speakers)} source "
            f"speakers available, less than requested "
            f"{args.num_speakers}."
        )
        selected_speakers = filtered_source_speakers
    else:
        # Randomly select speakers from sorted filtered list
        selected_speakers = random.sample(
            filtered_source_speakers, args.num_speakers)

    # Print selected speaker IDs
    print("Selected speaker IDs:")
    print(", ".join(selected_speakers))

    # Write selected speakers' lines to output file
    with open(args.output_file, 'w') as f:
        for speaker_id in selected_speakers:
            for line in source_speaker_lines[speaker_id]:
                f.write(f"{line}\n")

    # Validate that all selected speakers are in the output file
    output_speakers = set()
    with open(args.output_file, 'r') as f:
        for line in f:
            speaker_id = extract_speaker_id(line.strip())
            if speaker_id:
                output_speakers.add(speaker_id)

    # Compare the sets of speakers
    selected_speakers_set = set(selected_speakers)
    if output_speakers == selected_speakers_set:
        print(
            "Validation successful: All selected speakers found in "
            "output file."
        )
    else:
        print(
            "Validation error: Mismatch between selected speakers and "
            "output file."
        )
        missing = selected_speakers_set - output_speakers
        extra = output_speakers - selected_speakers_set

        if missing:
            print(f"Missing speakers in output: {', '.join(missing)}")
        if extra:
            print(f"Extra speakers in output: {', '.join(extra)}")

    print(
        f"Selected {len(selected_speakers)} speakers with a total of "
        f"{sum(len(source_speaker_lines[spk]) for spk in selected_speakers)} "
        f"utterances."
    )
    print(f"Results written to {args.output_file}")

    # Determine conversion mode based on filtered speakers
    conversion_mode = determine_conversion_mode(filtered_source_speakers,
                                                filtered_target_speakers)
    print(f"Conversion mode: {conversion_mode}")

    # Create mapping based on conversion mode
    if conversion_mode == 'many_to_few':
        output_dict, speaker_mapping = create_many_to_few_mapping(
            selected_speakers, target_dict, filtered_target_speakers)
        print(
            f"Mapping {len(selected_speakers)} source speakers to "
            f"{len(set(speaker_mapping.values()))} target speakers"
        )

        # Save the single modified dictionary
        with open(args.output_dict, "wb") as f:
            pickle.dump(output_dict, f)
        print(f"Modified dictionary written to {args.output_dict}")

        # Save the mapping table
        with open(args.mapping_table, "w") as f:
            f.write("Source_Speaker_ID\tTarget_Speaker_ID\n")
            for source_id, target_id in speaker_mapping.items():
                f.write(f"{source_id}\t{target_id}\n")

        print("Source Speaker → Target Speaker:")
        for source_id, target_id in speaker_mapping.items():
            print(f"  {source_id} → {target_id}")

    else:  # few_to_many
        # Get base directory for output
        output_base_dir = Path(args.output_dict).parent
        os.makedirs(output_base_dir, exist_ok=True)

        # Create separate files for each target speaker
        target_directories = create_few_to_many_mapping_per_target(
            selected_speakers, target_dict, filtered_target_speakers,
            output_base_dir)

        print(
            f"Created {len(target_directories)} target speaker "
            f"directories with dictionary files"
        )

        # Create summary mapping table in base directory
        with open(args.mapping_table, "w") as f:
            f.write("Target_Speaker_ID\tSource_Speaker_IDs\n")
            for target_id in sorted(target_directories.keys()):
                source_ids = ",".join(selected_speakers)
                f.write(f"{target_id}\t{source_ids}\n")

        print(
            f"Each target speaker maps to all {len(selected_speakers)} "
            f"source speakers"
        )
        print(
            f"Created directories for target speakers: "
            f"{', '.join(sorted(target_directories.keys()))}"
        )
        print(f"Summary mapping table written to {args.mapping_table}")
        print(
            "Individual mapping tables created in each target speaker directory"
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        usage="python create_convert_list_jvs.py --input_file <input.txt> "
        + "--output_file <output.txt> --source_dict <source.dict> "
        + "--target_dict <target.dict> --output_dict <output.dict> "
        + "--mapping_table <mapping_table.txt> [--dev_file <dev.txt>]",
        description="Select random speakers from JVS corpus and "
        + "create speaker conversion mappings.",
    )
    parser.add_argument('--input_file', type=Path, required=True,
                        help='Path to input text file with audio file paths')
    parser.add_argument('--output_file', type=Path, required=True,
                        help='Path to output text file')
    parser.add_argument('--dev_file', type=Path, required=False,
                        help='Path to dev file with audio file paths '
                        + '(optional, if not provided uses all speakers '
                        + 'from target dict)')
    parser.add_argument('--num_speakers', type=int, default=10,
                        help='Number of speakers to randomly select '
                        + '(default: 10)')
    parser.add_argument('--source_dict', type=Path, required=True,
                        help='Path to source speaker dictionary file')
    parser.add_argument('--target_dict', type=Path, required=True,
                        help='Path to target speaker dictionary file')
    parser.add_argument('--output_dict', type=Path, required=True,
                        help='Path to output speaker dictionary file '
                        + '(or base path for few-to-many mode)')
    parser.add_argument('--mapping_table', type=Path, required=True,
                        help='Path to save the speaker ID mapping table')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')

    args = parser.parse_args()

    main(args)
