"""
ReazonSpeech Dataset Download and Organization Script

This script downloads the ReazonSpeech dataset and organizes it by speech quality
into LibriSpeech-like splits.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.

TODO: Implement advanced quality assessment metrics and improve VAD integration.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset, Audio
from tqdm import tqdm
import parselmouth
from cleaning_audio import clean_and_extract_speech


def get_repo_root() -> Path:
    """
    Get the root directory of the git repository.

    Returns
    -------
    Path
        Path to the git repository root directory.
    """
    try:
        root = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"], text=True
        ).strip()
        return Path(root)
    except subprocess.CalledProcessError:
        # Not a git repo or command failed
        return Path(__file__).resolve().parent


def calculate_speech_quality(audio_array: np.ndarray, sr: int = 16000) -> float:
    """
    Calculate speech quality score based on SNR and spectral characteristics.

    Parameters
    ----------
    audio_array : np.ndarray
        Audio signal as numpy array.
    sr : int, optional
        Sampling rate, by default 16000.

    Returns
    -------
    float
        Quality score (higher is better). Returns -inf for invalid audio.

    Notes
    -----
    The quality score combines multiple acoustic features:
    - Signal-to-Noise Ratio (SNR)
    - Spectral centroid (brightness indicator)
    - Zero crossing rate (speech clarity indicator)
    """
    try:
        # Skip if audio is too short or empty
        if len(audio_array) < 1600:  # Less than 0.1 seconds
            return -float('inf')

        # Calculate SNR (Signal-to-Noise Ratio)
        stft = librosa.stft(audio_array)
        magnitude = np.abs(stft)

        # Estimate noise from first and last 10% of the signal
        noise_frames = max(1, int(0.1 * magnitude.shape[1]))

        noise_est = np.mean(np.concatenate([
            magnitude[:, :noise_frames],
            magnitude[:, -noise_frames:]
        ], axis=1), axis=1, keepdims=True)

        # Calculate SNR
        signal_power = np.mean(magnitude ** 2)
        noise_power = np.mean(noise_est ** 2)
        snr = 10 * np.log10(signal_power / (noise_power + 1e-10))

        # Calculate spectral centroid (brightness indicator)
        spectral_centroids = librosa.feature.spectral_centroid(y=audio_array, sr=sr)[
            0]
        spectral_centroid_mean = np.mean(spectral_centroids)

        # Calculate zero crossing rate (speech clarity indicator)
        zcr = librosa.feature.zero_crossing_rate(audio_array)[0]
        zcr_mean = np.mean(zcr)

        # Combine metrics into quality score
        quality_score = snr + (spectral_centroid_mean /
                               1000) - (zcr_mean * 100)

        return quality_score
    except Exception as e:
        print(f"Error calculating quality: {e}")
        return -float('inf')


def create_dataset_splits(
    quality_scores: List[Dict[str, Any]]
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Create dataset splits based on quality.

    Parameters
    ----------
    quality_scores : List[Dict[str, Any]]
        List of sample dictionaries containing quality scores and metadata.

    Returns
    -------
    Dict[str, List[Dict[str, Any]]]
        Dictionary mapping split names to lists of sample dictionaries.
        Split names include 'dev-clean', 'train_clean_100',
        'train_clean_360', 'dev-other', and 'train_other_500'.

    Notes
    -----
    The function creates LibriSpeech-like splits in order of quality:
    - dev-clean: 5 hours of highest quality audio
    - train_clean_100: 100 hours of clean training audio (second highest)
    - train_clean_360: 360 hours of clean training audio (third highest)
    - dev-other: 5 hours of higher quality audio from remaining
    - train_other_500: remaining audio for training
    """
    # Sort by quality (highest first)
    quality_scores.sort(key=lambda x: x['quality'], reverse=True)

    splits = {
        'dev-clean': [],
        'train_clean_100': [],
        'train_clean_360': [],
        'dev-other': [],
        'train_other_500': []
    }

    # Define target durations in seconds
    targets = [
        ('dev-clean', 5 * 3600),
        ('train_clean_100', 100 * 3600),
        ('train_clean_360', 360 * 3600),
        ('dev-other', 5 * 3600),
    ]

    current_target_idx = 0
    current_duration = 0

    for sample_data in quality_scores:
        if current_target_idx < len(targets):
            target_name, target_duration = targets[current_target_idx]

            if current_duration + sample_data['duration'] <= target_duration:
                splits[target_name].append(sample_data)
                current_duration += sample_data['duration']
            else:
                # Move to next target
                current_target_idx += 1
                current_duration = 0

                if current_target_idx < len(targets):
                    target_name, _ = targets[current_target_idx]
                    splits[target_name].append(sample_data)
                    current_duration += sample_data['duration']
                else:
                    splits['train_other_500'].append(sample_data)
        else:
            splits['train_other_500'].append(sample_data)

    return splits


def evaluate_and_organize_cache_files(cache_root: Path, dest_root: Path) -> None:
    """
    Evaluate cached audio files and organize them by quality.

    Parameters
    ----------
    cache_root : Path
        Path to the cache directory containing downloaded audio files.
    dest_root : Path
        Path to the destination directory for organized dataset.

    Notes
    -----
    This function processes all FLAC files in the cache directory,
    calculates quality scores, saves processed audio to a temporary
    directory, and organizes them into LibriSpeech-like splits based
    on audio quality and duration targets.
    """

    print(f"Loading audio files from cache: {cache_root}")

    # Create temporary directory for processed audio
    unorganized_dir = dest_root / "unorganized"
    unorganized_dir.mkdir(parents=True, exist_ok=True)

    quality_scores = []
    failed_samples = {}
    sample_index = 0

    # Iterate through cache directory structure
    for hash_dir in sorted(cache_root.iterdir()):
        if not hash_dir.is_dir():
            continue

        for id_dir in sorted(hash_dir.iterdir()):
            if not id_dir.is_dir():
                continue

            for audio_file in tqdm(
                sorted(id_dir.glob("*.flac")),
                desc=f"Evaluating audio files in {Path(id_dir).name}"
            ):
                try:
                    # Load and process audio file
                    audio_array, sr = clean_and_extract_speech(
                        audio_file,
                        apply_noise_reduction=True,
                        apply_vad=True,
                        apply_wiener=True,
                        apply_spectral_sub=True,
                        apply_formant_enhance=True,
                        apply_adaptive_equalization=True,
                    )

                    # Handle 2D array from clean_and_extract_speech
                    if audio_array.ndim > 1:
                        audio_array = audio_array.squeeze()

                    # Skip if audio is corrupted or empty
                    if audio_array is None or len(audio_array) == 0:
                        failed_samples[sample_index] = {
                            'audio_file': str(audio_file),
                            'reason': 'Corrupted or empty audio'
                        }
                        print(f"Corrupted or empty audio: {audio_file}")
                        sample_index += 1
                        continue

                    speech_length = len(audio_array)
                    speech_sec = speech_length / sr

                    if speech_sec < 1.5:
                        failed_samples[sample_index] = {
                            'audio_file': str(audio_file),
                            'reason': f'short duration ({speech_sec:.2f}s)'
                        }
                        sample_index += 1
                        continue

                    # Skip if valid f0 does not exist
                    sound = parselmouth.Sound(
                        audio_array, sampling_frequency=sr
                    )

                    # Extract pitch using Parselmouth
                    pitch = sound.to_pitch(
                        time_step=0.01,
                        pitch_floor=50.0,
                        pitch_ceiling=500.0
                    )

                    # Get F0 values
                    f0_values = pitch.selected_array['frequency']

                    # Filter out zero/nan values and values outside range
                    valid_f0 = f0_values[
                        (f0_values > 0) & (~np.isnan(f0_values))
                    ]

                    if len(valid_f0) == 0:
                        failed_samples[sample_index] = {
                            'audio_file': str(audio_file),
                            'reason': 'No valid F0 values detected'
                        }
                        sample_index += 1
                        continue

                    # Calculate quality score
                    quality_score = calculate_speech_quality(audio_array, sr)

                    # Skip files with invalid quality scores
                    if quality_score == -float('inf'):
                        failed_samples[sample_index] = {
                            'audio_file': str(audio_file),
                            'reason': 'Invalid quality score'
                        }
                        print(f"Invalid quality score: {audio_file}")
                        sample_index += 1
                        continue

                    # Keep original filename for processed audio
                    original_filename = audio_file.name
                    processed_path = unorganized_dir / original_filename

                    # Save processed audio to unorganized directory
                    sf.write(processed_path, audio_array, sr)

                    # Store metadata with path to processed file
                    quality_scores.append({
                        'index': sample_index,
                        'file_path': str(processed_path.absolute()),
                        'original_file': str(audio_file.absolute()),
                        'name': processed_path.name,
                        'quality': quality_score,
                        'duration': len(audio_array) / sr,
                        'sampling_rate': sr
                    })

                except Exception as e:
                    failed_samples[sample_index] = {
                        'audio_file': str(audio_file),
                        'reason': f'Processing error: {str(e)}'
                    }
                    sample_index += 1
                    continue

                sample_index += 1

    print(f"Successfully processed {len(quality_scores)} samples, "
          f"failed on {len(failed_samples)} samples")
    print(f"Processed audio saved to: {unorganized_dir}")

    if len(quality_scores) == 0:
        print("Error: No valid samples found!")
        return

    # Organize samples into splits
    splits = create_dataset_splits(quality_scores)

    # Save metadata
    save_metadata(dest_root, splits, sample_index, failed_samples)

    # Save organized dataset from unorganized directory
    save_organized_dataset(dest_root, splits)

    print(f"Organized dataset created. "
          f"Unorganized files remain at: {unorganized_dir}")


def save_organized_dataset(
    dest_root: Path,
    splits: Dict[str, List[Dict[str, Any]]],
) -> None:
    """
    Save organized dataset to disk by copying files from unorganized directory.

    Parameters
    ----------
    dest_root : Path
        Root directory for saving the organized dataset.
    splits : Dict[str, List[Dict[str, Any]]]
        Dictionary mapping split names to sample lists.

    Notes
    -----
    This function creates directory structure for each split and copies
    processed audio files from the unorganized directory.
    """

    for split_name, samples in tqdm(
        splits.items(), desc="Saving dataset splits"
    ):
        split_dir = dest_root / split_name.replace('_', '-')
        split_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving {split_name} ({len(samples)} files)...")

        for sample_data in tqdm(
            samples, desc=f"Processing {split_name}", leave=False
        ):
            try:
                # Get path to processed audio file
                processed_path = Path(sample_data['file_path'])

                if not processed_path.exists():
                    print(f"Warning: Processed file not found: "
                          f"{processed_path}")
                    continue

                # Use the original filename stored in metadata
                filename = sample_data['name']
                dest_file = split_dir / filename

                # Copy file to organized directory
                shutil.copy2(processed_path, dest_file)

            except Exception as e:
                print(
                    f"Error saving file for sample {sample_data['index']}: {e}"
                )
                continue
    _cleanup_unorganized_directory(dest_root)


def _cleanup_unorganized_directory(dest_root: Path) -> None:
    """
    Remove the unorganized directory after successful organization.

    Parameters
    ----------
    dest_root : Path
        Root directory containing the unorganized subdirectory.

    Notes
    -----
    This function should be called after verifying that the organized
    dataset was created successfully.
    """
    unorganized_dir = dest_root / "unorganized"
    if unorganized_dir.exists():
        print(f"Removing unorganized directory: {unorganized_dir}")
        shutil.rmtree(unorganized_dir)
        print("Cleanup complete.")


def save_metadata(
    dest_root: Path,
    splits: Dict[str, List[Dict[str, Any]]],
    total_samples: int,
    failed_samples: Dict[int, Dict[str, str]]  # Updated type hint
) -> None:
    """
    Save metadata about the organized dataset.

    Parameters
    ----------
    dest_root : Path
        Root directory for saving metadata.
    splits : Dict[str, List[Dict[str, Any]]]
        Dictionary mapping split names to sample lists.
    total_samples : int
        Total number of samples processed.
    failed_samples : Dict[int, Dict[str, str]]
        Dictionary mapping sample indices to failure information including
        audio file path and reason for failure.

    Notes
    -----
    Saves a JSON file containing statistics about the dataset organization
    including sample counts, durations, and detailed failure information.
    """
    metadata = {
        'total_samples': total_samples,
        'processed_samples': sum(len(samples) for samples in splits.values()),
        'failed_samples': len(failed_samples),
        'splits': {name: len(samples) for name, samples in splits.items()},
        'durations': {
            name: sum(s['duration'] for s in samples) / 3600
            for name, samples in splits.items()
        },
        'failed_samples_details': failed_samples  # Changed from failed_indices
    }

    with open(dest_root / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("Dataset organization complete!")
    print(f"Organized files saved to: {dest_root}")
    print(f"Metadata saved to {dest_root / 'metadata.json'}")


def load_reazonspeech_dataset(
    subset: str = "medium",
    cache_dir: Optional[str] = None,
    dest_root: Optional[str] = None,
    organize: bool = False,
    remove_cache: bool = False
) -> Path:
    """
    Load ReazonSpeech dataset and optionally organize it.

    Parameters
    ----------
    subset : str, optional
        Dataset subset to download, by default "medium".
        Available options include "small", "medium", "large", "all".
    cache_dir : str, optional
        Cache directory for temporary files, by default None.
        If None, uses <repo_root>/cache.
    dest_root : str, optional
        Destination directory, by default None.
        If None, uses <repo_root>/ReazonSpeech.
    organize : bool, optional
        Whether to organize dataset by quality, by default False.
        If True, creates LibriSpeech-like splits based on audio quality.
    remove_cache : bool, optional
        Whether to remove cache directory after processing, by default False.

    Returns
    -------
    Path
        Path to the processed dataset directory.

    Notes
    -----
    This function downloads the ReazonSpeech dataset using HuggingFace datasets.
    If organize=True, it evaluates audio quality and creates splits similar
    to LibriSpeech structure for training speech processing models.
    """
    # Path to destination directory
    if dest_root is None:
        repo_root = get_repo_root()
        dest_root = Path(f"{repo_root}/ReazonSpeech")
    else:
        dest_root = Path(dest_root)

    dest_root.mkdir(parents=True, exist_ok=True)
    # Load dataset to trigger download and caching
    ds = load_dataset("reazon-research/reazonspeech", subset, trust_remote_code=True,
                      cache_dir=cache_dir)
    ds = ds.cast_column("audio", Audio(decode=True))
    cache_root = Path(cache_dir) / "downloads/extracted"

    if organize:
        # Evaluate and organize cached files
        evaluate_and_organize_cache_files(cache_root, dest_root)

    if remove_cache:
        if cache_dir and Path(cache_dir).exists():
            shutil.rmtree(cache_dir)

    print(f"Dataset processing complete for {subset}.")
    return dest_root


if __name__ == "__main__":
    repo_root = get_repo_root()
    parser = argparse.ArgumentParser(
        description="Download and organize ReazonSpeech dataset")
    parser.add_argument(
        "--subset", type=str, default="medium",
        help="Subset to download (default: medium)")
    parser.add_argument(
        "--cache_dir", type=str, default=f"{repo_root}/cache",
        help="Cache directory for datasets (default: <repo_root>/cache)")
    parser.add_argument(
        "--dest_root", type=str, default=None,
        help="Destination root directory (default: <repo_root>/ReazonSpeech/<subset>)")
    parser.add_argument(
        "--organize", action="store_true",
        help="Organize dataset by quality during download")
    parser.add_argument(
        "--remove_cache", action="store_true",
        help="Remove cache directory after processing")
    args = parser.parse_args()

    # Download and process
    audio_dir = load_reazonspeech_dataset(
        subset=args.subset,
        cache_dir=args.cache_dir,
        dest_root=args.dest_root,
        organize=args.organize,
        remove_cache=args.remove_cache
    )
