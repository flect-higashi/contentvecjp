"""
Module to update JSON configuration files with new speaker embedding
and optionally f0 statistics paths.

Copyright (c) 2025 Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import json
import argparse
from pathlib import Path


def update_spk_emb_path(config_file, new_spk_emb_path, output_file=None):
    """
    Update the spk_emb path in a JSON configuration file.

    Parameters
    ----------
    config_file : str
        Path to the input JSON configuration file.
    new_spk_emb_path : str
        New path for the spk_emb field.
    output_file : str, optional
        Path to save the updated configuration. If None, overwrites
        the input file.

    Returns
    -------
    bool
        True if successful, False otherwise.
    """
    try:
        # Read the configuration file
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # Update the spk_emb path
        old_path = config.get('spk_emb', 'Not found')
        config['spk_emb'] = new_spk_emb_path

        # Determine output file path
        if output_file is None:
            output_file = config_file

        # Write the updated configuration
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)

        print("Successfully updated spk_emb path:")
        print(f"  Old path: {old_path}")
        print(f"  New path: {new_spk_emb_path}")
        print(f"  Config saved to: {output_file}")

        return True

    except FileNotFoundError:
        print(f"Error: Configuration file '{config_file}' not found.")
        return False
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in file '{config_file}': {e}")
        return False
    except KeyError:
        print("Error: 'spk_emb' field not found in configuration.")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


def update_config_paths(base_config, spk_emb_path, f0_path=None):
    """
    Update configuration with new spk_emb and optionally f0_stats paths.

    Parameters
    ----------
    base_config : dict
        Base configuration dictionary.
    spk_emb_path : str or Path
        New path for the spk_emb field.
    f0_path : str or Path, optional
        New path for the f0_stats field.

    Returns
    -------
    dict
        Updated configuration dictionary.
    """
    updated_config = base_config.copy()
    updated_config['spk_emb'] = str(Path(spk_emb_path).absolute())

    if f0_path is not None:
        updated_config['f0_stats'] = str(Path(f0_path).absolute())

    return updated_config


def update_config_for_single_dict(config_file, dict_path, output_dir=None,
                                  f0_path=None):
    """
    Create updated config file for a single spk2info dict file.

    Parameters
    ----------
    config_file : Path
        Path to the input JSON configuration file.
    dict_path : Path
        Path to the spk2info dict file.
    output_dir : Path, optional
        Directory to save the config file. If None, saves in the same
        directory as the dict file.
    f0_path : Path, optional
        Path to the f0 stats file. If provided, updates f0_stats field.

    Returns
    -------
    bool
        True if successful, False otherwise.
    """
    try:
        # Read the original configuration file
        with open(config_file, 'r', encoding='utf-8') as f:
            base_config = json.load(f)

        dict_path = Path(dict_path)
        if not dict_path.exists():
            print(f"Error: Dictionary file '{dict_path}' not found.")
            return False

        # Verify f0_path exists if provided
        if f0_path is not None:
            f0_path = Path(f0_path)
            if not f0_path.exists():
                print(f"Error: F0 stats file '{f0_path}' not found.")
                return False

        # Determine output directory
        if output_dir is None:
            output_dir = dict_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        # Create updated config
        updated_config = update_config_paths(base_config, dict_path, f0_path)

        # Save config file
        config_output_path = output_dir / "config.json"
        with open(config_output_path, 'w', encoding='utf-8') as f:
            json.dump(updated_config, f, indent=4, ensure_ascii=False)

        print(f"Created config file: {config_output_path}")
        print(f"  spk_emb path: {dict_path.absolute()}")
        if f0_path is not None:
            print(f"  f0_stats path: {f0_path.absolute()}")

        return True

    except FileNotFoundError:
        print(f"Error: Configuration file '{config_file}' not found.")
        return False
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in file '{config_file}': {e}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


def update_configs_for_speaker_directories(config_file, output_base_dir,
                                           f0_path=None):
    """
    Create updated config files for each speaker directory.

    This function scans the output_base_dir for speaker directories
    (containing spk2info_<id>.dict files) and creates a config.json
    in each directory with the appropriate spk_emb path.

    Parameters
    ----------
    config_file : Path
        Path to the input JSON configuration file.
    output_base_dir : Path
        Base directory containing speaker subdirectories.
    f0_path : Path, optional
        Path to the f0 stats file. If provided, updates f0_stats field
        in all config files.

    Returns
    -------
    int
        Number of config files successfully created.
    """
    try:
        # Read the original configuration file
        with open(config_file, 'r', encoding='utf-8') as f:
            base_config = json.load(f)

        output_base_dir = Path(output_base_dir)
        if not output_base_dir.exists():
            print(f"Error: Output directory '{output_base_dir}' not found.")
            return 0

        # Verify f0_path exists if provided
        if f0_path is not None:
            f0_path = Path(f0_path)
            if not f0_path.exists():
                print(f"Error: F0 stats file '{f0_path}' not found.")
                return 0

        success_count = 0

        # Find all speaker directories
        speaker_dirs = [d for d in output_base_dir.iterdir()
                        if d.is_dir() and (d.name.isdigit() or d.name.startswith("jvs"))]

        if not speaker_dirs:
            print(f"Warning: No speaker directories found in "
                  f"'{output_base_dir}'")
            return 0

        print(f"Found {len(speaker_dirs)} speaker directories")
        if f0_path is not None:
            print(f"Using f0_stats path: {f0_path.absolute()}")

        for speaker_dir in sorted(speaker_dirs):
            speaker_id = speaker_dir.name

            # Check if spk2info dict file exists
            dict_filename = f"spk2info_{speaker_id}.dict"
            dict_path = speaker_dir / dict_filename

            if not dict_path.exists():
                print(
                    f"Warning: {dict_path} not found, skipping "
                    f"directory {speaker_id}"
                )
                continue

            # Create updated config for this speaker
            speaker_config = update_config_paths(
                base_config, dict_path, f0_path
            )

            # Save config file in speaker directory
            config_output_path = speaker_dir / "config.json"
            with open(config_output_path, 'w', encoding='utf-8') as f:
                json.dump(speaker_config, f, indent=4, ensure_ascii=False)

            print(
                f"Created config for speaker {speaker_id}: "
                f"{config_output_path}"
            )
            success_count += 1

        print(f"Successfully created {success_count} config files")
        return success_count

    except FileNotFoundError:
        print(f"Error: Configuration file '{config_file}' not found.")
        return 0
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in file '{config_file}': {e}")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        return 0


def determine_path_type(path):
    """
    Determine if the given path is a dict file or directory.

    Parameters
    ----------
    path : Path
        Path to analyze.

    Returns
    -------
    str
        'dict_file' if path is a .dict file, 'directory' if path is
        a directory, 'unknown' otherwise.
    """
    path = Path(path)

    if path.is_file() and path.suffix == '.dict':
        return 'dict_file'
    elif path.is_dir():
        return 'directory'
    else:
        return 'unknown'


def main():
    """
    Main function to handle command line arguments and execute the update.
    """
    parser = argparse.ArgumentParser(
        usage="python update_config.py <config_file> <target_path> "
              "[--f0_path F0_PATH]",
        description="Create config files with updated spk_emb and "
        "optionally f0_stats paths. Target can be a single "
        ".dict file or a directory containing speaker "
        "subdirectories.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        'config_file',
        type=Path,
        help='Path to the JSON configuration file'
    )

    parser.add_argument(
        'target_path',
        type=Path,
        help='Path to either a single spk2info.dict file or a directory '
             'containing speaker subdirectories'
    )

    parser.add_argument(
        '--output_dir',
        type=Path,
        help='Output directory for config file when target is a single '
             'dict file (optional, defaults to dict file directory)'
    )

    parser.add_argument(
        '--f0_path',
        type=Path,
        help='Path to f0 stats file. If provided, updates the f0_stats '
             'field in all generated config files'
    )

    args = parser.parse_args()

    # Determine the type of target path
    path_type = determine_path_type(args.target_path)

    if path_type == 'dict_file':
        print(f"Processing single dict file: {args.target_path}")
        success = update_config_for_single_dict(
            config_file=args.config_file,
            dict_path=args.target_path,
            output_dir=args.output_dir,
            f0_path=args.f0_path
        )
        if success:
            print("Config file created successfully.")
        else:
            print("Failed to create config file.")

    elif path_type == 'directory':
        print(f"Processing directory: {args.target_path}")
        success_count = update_configs_for_speaker_directories(
            config_file=args.config_file,
            output_base_dir=args.target_path,
            f0_path=args.f0_path
        )
        if success_count > 0:
            print(f"Successfully processed {success_count} directories.")
        else:
            print("No config files were created.")

    else:
        print(
            f"Error: '{args.target_path}' is not a valid .dict file or directory."
        )


if __name__ == '__main__':
    main()
