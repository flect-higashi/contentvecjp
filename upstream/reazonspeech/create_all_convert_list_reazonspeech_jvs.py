"""
Create a speaker dictionary where all ReazonSpeech speakers map to a single
JVS speaker's embedding/value.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import argparse
from pathlib import Path
import pickle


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


def create_cross_dict_mapping(source_dict, target_dict, target_speaker_id):
    """
    Create mapping where all source speakers use the target speaker's value
    from a different dictionary.

    Parameters
    ----------
    source_dict : dict
        Source speaker dictionary (ReazonSpeech).
    target_dict : dict
        Target speaker dictionary (JVS).
    target_speaker_id : str
        Target speaker ID from JVS whose value will be used for all speakers.

    Returns
    -------
    tuple
        (output_dict, speaker_mapping) where output_dict contains mappings
        and speaker_mapping tracks the assignments.
    """
    source_train_data = source_dict.get("train", {})
    source_valid_data = source_dict.get("valid", {})
    target_train_data = target_dict.get("train", {})

    if target_speaker_id not in target_train_data:
        raise ValueError(f"Target speaker {target_speaker_id} not found "
                         f"in target dictionary train data")

    # Get the target speaker's value from JVS dictionary
    target_value = target_train_data[target_speaker_id]

    # Create output dictionary with all ReazonSpeech speakers mapped to JVS target value
    output_dict = {
        "train": {},
        "valid": {}
    }

    speaker_mapping = {}

    # Map all train speakers from ReazonSpeech to JVS target speaker's value
    for speaker_id in source_train_data.keys():
        output_dict["train"][speaker_id] = target_value
        speaker_mapping[speaker_id] = target_speaker_id

    # Map all valid speakers from ReazonSpeech to JVS target speaker's value
    for speaker_id in source_valid_data.keys():
        output_dict["valid"][speaker_id] = target_value
        speaker_mapping[speaker_id] = target_speaker_id

    return output_dict, speaker_mapping


def main(args):
    """
    Main function to process the speaker dictionaries and create cross-dictionary mapping.

    Parameters
    ----------
    args : argparse.Namespace
        Command line arguments.
    """
    # Load source dictionary (ReazonSpeech)
    print(f"Loading source dictionary (ReazonSpeech): {args.source_dict}")
    with open(args.source_dict, "rb") as f:
        source_dict = pickle.load(f)

    # Load target dictionary (JVS)
    print(f"Loading target dictionary (JVS): {args.target_dict}")
    with open(args.target_dict, "rb") as f:
        target_dict = pickle.load(f)

    # Get available speakers from both dictionaries
    source_speakers = get_valid_speakers_from_dict(source_dict)
    target_speakers = get_valid_speakers_from_dict(target_dict)

    print(
        f"Found {len(source_speakers)} speakers in source dictionary (ReazonSpeech)")
    print(f"Found {len(target_speakers)} speakers in target dictionary (JVS)")

    # Validate target speaker exists in JVS dictionary
    if args.target_id not in target_speakers:
        print(f"Error: Target speaker {args.target_id} not found "
              f"in JVS dictionary")
        print(f"Available JVS speakers: {', '.join(target_speakers[:10])}"
              f"{'...' if len(target_speakers) > 10 else ''}")
        return

    print(f"Using JVS target speaker: {args.target_id}")

    # Create cross-dictionary mapping
    try:
        output_dict, speaker_mapping = create_cross_dict_mapping(
            source_dict, target_dict, args.target_id)

        train_count = len(output_dict.get("train", {}))
        valid_count = len(output_dict.get("valid", {}))
        total_count = train_count + valid_count

        print(f"Created mapping for {total_count} ReazonSpeech speakers")
        print(f"  Train speakers: {train_count}")
        print(f"  Valid speakers: {valid_count}")
        print(
            f"All ReazonSpeech speakers now map to JVS speaker: {args.target_id}")

        # Save the modified dictionary
        print(f"Saving output dictionary: {args.output_dict}")
        args.output_dict.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_dict, "wb") as f:
            pickle.dump(output_dict, f)

        # Save the mapping table if specified
        if hasattr(args, 'mapping_table') and args.mapping_table:
            print(f"Saving mapping table: {args.mapping_table}")
            args.mapping_table.parent.mkdir(parents=True, exist_ok=True)
            with open(args.mapping_table, "w") as f:
                f.write("Source_Speaker_ID\tTarget_Speaker_ID\n")
                for source_id, target_id in sorted(speaker_mapping.items()):
                    f.write(f"{source_id}\t{target_id}\n")

            print(f"Mapping table written to {args.mapping_table}")

        # Print summary
        print("\nSummary:")
        print(f"  ReazonSpeech train speakers: {train_count}")
        print(f"  ReazonSpeech valid speakers: {valid_count}")
        print(f"  Total ReazonSpeech speakers: {total_count}")
        print(f"  All mapped to JVS speaker: {args.target_id}")
        print(f"  Output dictionary saved to: {args.output_dict}")

        # Show a few example mappings
        example_speakers = list(speaker_mapping.keys())[:5]
        if example_speakers:
            print("\nExample mappings:")
            for speaker_id in example_speakers:
                print(f"  {speaker_id} → {args.target_id}")
            if len(speaker_mapping) > 5:
                print(f"  ... and {len(speaker_mapping) - 5} more")

    except ValueError as e:
        print(f"Error: {e}")
        return

    except Exception as e:
        print(f"Unexpected error: {e}")
        return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Map all speakers in ReazonSpeech dictionary to use the "
        "embedding/value of a specified JVS speaker from JVS dictionary. "
        "Creates a new dictionary where all ReazonSpeech speaker keys "
        "point to the same JVS speaker value.",
    )
    parser.add_argument('--source_dict', type=Path, required=True,
                        help='Path to source speaker dictionary file (ReazonSpeech)')
    parser.add_argument('--target_dict', type=Path, required=True,
                        help='Path to target speaker dictionary file (JVS)')
    parser.add_argument('--target_id', type=str, required=True,
                        help='JVS speaker ID whose value will be used for all '
                             'ReazonSpeech speakers')
    parser.add_argument('--output_dict', type=Path, required=True,
                        help='Path to output speaker dictionary file')
    parser.add_argument('--mapping_table', type=Path, required=False,
                        help='Path to save the speaker ID mapping table '
                             '(optional)')

    args = parser.parse_args()

    main(args)
