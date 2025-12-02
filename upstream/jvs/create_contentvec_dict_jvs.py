"""
Create ContentVec dictionary with speaker embeddings and f0 statistics for JVS corpus.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
from torchaudio.compliance import kaldi
import torchaudio
import argparse
# from resemblyzer import VoiceEncoder, preprocess_wav
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle
import parselmouth
from collections import defaultdict
import soundfile as sf

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# encoder = VoiceEncoder()
encoder = torch.hub.load(
    "sarulab-speech/xvector_jtubespeech",
    "xvector",
    trust_repo=True
)


def load_jvs_speaker_metadata(gender_f0_file):
    """
    Load speaker gender and f0 range information from gender_f0range.txt file.

    Parameters
    ----------
    gender_f0_file : Path
        Path to gender_f0range.txt file

    Returns
    -------
    dict
        Dictionary mapping speaker_id to (gender, f0_min, f0_max)
    """
    speaker_info = {}

    with open(gender_f0_file, 'r') as f:
        # Skip header line
        next(f)
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                if len(parts) >= 4:
                    speaker_id = parts[0]
                    gender = parts[1]
                    f0_min = float(parts[2])
                    f0_max = float(parts[3])
                    speaker_info[speaker_id] = (gender, f0_min, f0_max)

    return speaker_info


def extract_f0_detailed(audio_path, sample_rate=16000, hop_length=160,
                        f0_min=50, f0_max=500):
    """
    Extract both F0 statistics and frame-level F0 values.

    Parameters
    ----------
    audio_path : str
        Path to audio file
    sample_rate : int
        Target sample rate
    hop_length : int
        Hop length for pitch extraction
    f0_min : float
        Minimum F0 value
    f0_max : float
        Maximum F0 value

    Returns
    -------
    tuple
        (f0_mean, f0_all_values) where f0_all_values is for statistics
    """
    try:
        # Load audio using soundfile
        audio_np, orig_sr = sf.read(audio_path)

        # Convert to numpy array if needed
        if not isinstance(audio_np, np.ndarray):
            audio_np = np.array(audio_np)

        # Convert to mono if stereo
        if audio_np.ndim > 1:
            audio_np = np.mean(audio_np, axis=1)

        # Resample if necessary using Parselmouth
        if orig_sr != sample_rate:
            sound = parselmouth.Sound(audio_np, sampling_frequency=orig_sr)
            sound = sound.resample(sample_rate)
            audio_np = sound.values[0]

        # Create Parselmouth Sound object
        sound = parselmouth.Sound(audio_np, sampling_frequency=sample_rate)

        # Calculate time step from hop length
        time_step = hop_length / sample_rate

        # Extract pitch using Parselmouth
        pitch = sound.to_pitch(
            time_step=time_step,
            pitch_floor=f0_min,
            pitch_ceiling=f0_max
        )

        # Get F0 values
        f0_values = pitch.selected_array['frequency']

        # Filter out zero/nan values and values outside range
        valid_f0 = f0_values[
            (f0_values > 0) &
            (f0_values >= f0_min) &
            (f0_values <= f0_max) &
            (~np.isnan(f0_values))
        ]

        # Calculate mean for speaker dict
        if len(valid_f0) > 0:
            f0_mean = float(np.mean(valid_f0))
        else:
            f0_mean = 0.0

        return f0_mean, valid_f0

    except Exception as e:
        raise ValueError(f"Error processing {audio_path}: {e}")


def extract_embedding(filepath):
    """
    Extract speaker embedding using resemblyzer.

    Embeddings from: Generalized End-To-End Loss for Speaker Verification

    Parameters
    ----------
    filepath : str
        Path to audio file

    Returns
    -------
    torch.Tensor
        Speaker embedding vector
    """
    try:
        """Using resemblyzer for embedding extraction"""
        # wav = preprocess_wav(filepath)
        # file_embedding = encoder.embed_utterance(wav)
        # embedding = torch.tensor(file_embedding)

        """Using xvector_jtubespeech for embedding extraction"""
        wav, sr = torchaudio.load(filepath)
        mfcc = kaldi.mfcc(wav, num_ceps=24, num_mel_bins=24)
        mfcc = mfcc.unsqueeze(0)
        xvector = encoder.vectorize(mfcc)
        embedding = xvector.to("cpu").detach()[0]

        return embedding
    except Exception as e:
        raise ValueError(f"Error extracting embedding from {filepath}: {e}")


def extract_speaker_id_from_jvs_path(audio_path):
    """
    Extract speaker ID from JVS audio file path.

    The format is :
    {speaker_id}/{voice_subset}/wav24kHz16bit/{audio_file}.wav

    Parameters
    ----------
    audio_path: str
        Relative path like 'jvs001/nonpara30/wav24kHz16bit/BASIC5000_0001.wav'

    Returns
    -------
    str
        Speaker ID(e.g., 'jvs001')
    """
    path_parts = audio_path.split('/')
    if len(path_parts) >= 1:
        # The speaker ID is the first directory
        speaker_id = path_parts[0]
        return speaker_id
    else:
        raise ValueError(f"Invalid JVS audio path: {audio_path}")


def calculate_speaker_averages(speaker_data, speaker_info, train_only=False):
    """
    Calculate average embeddings and f0 statistics per speaker by split.

    Parameters
    ----------
    speaker_data: dict
        Raw speaker data from processing organized by split
    speaker_info: dict
        Speaker info mapping(gender, f0_min, f0_max)
    train_only: bool
        If True, output all data under 'train' key only

    Returns
    -------
    dict
        Dictionary with averaged speaker statistics by split
    """
    if train_only:
        speaker_averages = {'train': {}, 'valid': {}}

        # Combine all speakers into train key
        combined_speakers = {}
        for split in ['train', 'valid']:
            for speaker_id, utterances in speaker_data[split].items():
                if speaker_id not in combined_speakers:
                    combined_speakers[speaker_id] = []
                combined_speakers[speaker_id].extend(utterances)

        # Process combined speakers
        for speaker_id, utterances in combined_speakers.items():
            if not utterances:
                continue

            # Calculate average embedding
            embeddings = [utt['embedding'] for utt in utterances]
            avg_embedding = torch.stack(embeddings).mean(dim=0)

            # Calculate average f0 statistics
            f0_means = [utt['f0_mean'] for utt in utterances
                        if utt['f0_mean'] > 0]

            if f0_means:
                f0_avg = np.mean(f0_means)
            else:
                f0_avg = 0.0

            # Get speaker-specific f0 ranges from metadata
            if speaker_id in speaker_info:
                gender, f0_min_range, f0_max_range = speaker_info[speaker_id]
            else:
                print(f"Warning: Speaker info not found for {speaker_id}")
                f0_min_range, f0_max_range = 50, 500  # Default values

            # Store in train key only
            speaker_averages['train'][speaker_id] = (
                avg_embedding.numpy(),
                (f0_min_range, f0_max_range, np.float64(f0_avg))
            )

        return speaker_averages

    else:
        # Original behavior - separate train and valid
        speaker_averages = {
            'train': {},
            'valid': {}
        }

        for split in ['train', 'valid']:
            for speaker_id, utterances in speaker_data[split].items():
                if not utterances:
                    continue

                # Calculate average embedding
                embeddings = [utt['embedding'] for utt in utterances]
                avg_embedding = torch.stack(embeddings).mean(dim=0)

                # Calculate average f0 statistics
                f0_means = [utt['f0_mean'] for utt in utterances
                            if utt['f0_mean'] > 0]

                if f0_means:
                    f0_avg = np.mean(f0_means)
                else:
                    f0_avg = 0.0

                # Get speaker-specific f0 ranges from metadata
                if speaker_id in speaker_info:
                    gender, f0_min_range, f0_max_range = speaker_info[speaker_id]
                else:
                    print(f"Warning: Speaker info not found for {speaker_id}")
                    f0_min_range, f0_max_range = 50, 500  # Default values

                # Store as tuple: (embedding_array, (f0_min, f0_max, f0_avg))
                speaker_averages[split][speaker_id] = (
                    avg_embedding.numpy(),
                    (f0_min_range, f0_max_range, np.float64(f0_avg))
                )

        return speaker_averages


def process_tsv_files_unified(
    train_tsv, valid_tsv, dataset_root,
    speaker_info, create_f0_stats=False,
    sample_rate=16000, hop_length=160
):
    """
    Process train and dev TSV files with unified processing.

    Parameters
    ----------
    train_tsv: Path
        Path to train TSV file
    valid_tsv: Path or None
        Path to dev TSV file(optional)
    dataset_root: Path
        Root directory of JVS dataset
    speaker_info: dict
        Dictionary mapping speaker_id to(gender, f0_min, f0_max)
    create_f0_stats: bool
        Whether to collect F0 statistics data
    sample_rate: int
        Target sample rate for F0 extraction
    hop_length: int
        Hop length for F0 extraction

    Returns
    -------
    tuple
        (speaker_data, speaker_f0_values) where speaker_f0_values is only
        populated if create_f0_stats is True
    """
    speaker_data = {
        'train': defaultdict(list),
        'valid': defaultdict(list)
    }

    speaker_f0_values = defaultdict(list) if create_f0_stats else None

    # Process train files
    process_split_unified(
        train_tsv, 'train', dataset_root, speaker_info,
        speaker_data, speaker_f0_values, create_f0_stats,
        sample_rate, hop_length
    )

    # Process valid files if provided
    if valid_tsv is not None:
        process_split_unified(
            valid_tsv, 'valid', dataset_root, speaker_info,
            speaker_data, speaker_f0_values, create_f0_stats,
            sample_rate, hop_length
        )

    return speaker_data, speaker_f0_values


def process_split_unified(
    tsv_file, split, dataset_root, speaker_info,
    speaker_data, speaker_f0_values, create_f0_stats,
    sample_rate, hop_length
):
    """
    Process a single TSV file with unified feature extraction.

    Parameters
    ----------
    tsv_file: Path
        Path to TSV file
    split: str
        Data split name('train' or 'valid')
    dataset_root: Path
        Root directory of JVS dataset
    speaker_info: dict
        Dictionary mapping speaker_id to(gender, f0_min, f0_max)
    speaker_data: dict
        Dictionary to store speaker embedding data
    speaker_f0_values: dict or None
        Dictionary to store F0 values for statistics
    create_f0_stats: bool
        Whether to collect F0 statistics data
    sample_rate: int
        Target sample rate for F0 extraction
    hop_length: int
        Hop length for F0 extraction
    """
    print(f"Processing {split} TSV file: {tsv_file}")

    with open(tsv_file, 'r') as f:
        lines = f.readlines()

    # First line is dataset root path
    if len(lines) < 2:
        print(f"Warning: {tsv_file} has insufficient data")
        return

    # Process audio files
    desc = f"Processing {split} files"
    if create_f0_stats:
        desc += " (with F0 stats)"

    for line in tqdm(lines[1:], desc=desc):
        parts = line.strip().split('\t')
        if len(parts) < 2:
            continue

        rel_path = parts[0]

        # Get full audio path
        audio_path = dataset_root / rel_path

        if not audio_path.exists():
            continue

        # Extract speaker ID from JVS path
        speaker_id = extract_speaker_id_from_jvs_path(rel_path)

        # Skip if speaker not found in metadata
        if speaker_id not in speaker_info:
            print(f"Warning: Speaker {speaker_id} not found in metadata")
            continue

        # Get speaker-specific info
        gender, f0_min, f0_max = speaker_info[speaker_id]

        # Extract features - unified processing
        embedding = extract_embedding(str(audio_path))

        if create_f0_stats:
            # Extract detailed F0 information using speaker-specific ranges
            f0_mean, f0_values = extract_f0_detailed(
                str(audio_path), sample_rate, hop_length, f0_min, f0_max
            )

            # Store F0 values for statistics if requested
            if len(f0_values) > 0:
                # Use speaker_id as string for JVS (not converting to int)
                speaker_f0_values[speaker_id].extend(f0_values)
        else:
            # Simple F0 extraction for speaker dict only
            try:
                snd = parselmouth.Sound(str(audio_path))
                pitch = snd.to_pitch(pitch_floor=f0_min, pitch_ceiling=f0_max)
                pitch_values = pitch.selected_array['frequency']
                voiced_pitch = pitch_values[pitch_values > 0]

                if len(voiced_pitch) > 0:
                    f0_mean = float(voiced_pitch.mean())
                else:
                    f0_mean = 0.0
            except Exception:
                raise ValueError(f"Error extracting F0 from {audio_path}")

        # Store speaker data
        speaker_data[split][speaker_id].append({
            'embedding': embedding,
            'f0_max': f0_max,
            'f0_min': f0_min,
            'f0_mean': f0_mean,
        })


def create_f0_stats_from_collected_data(speaker_f0_values, output_path):
    """
    Create F0 statistics file from collected F0 data.

    Parameters
    ----------
    speaker_f0_values: dict
        Dictionary mapping speaker_id to list of F0 values
    output_path: str or Path
        Path to save output F0 statistics file
    """
    print("Computing F0 statistics from collected data...")

    # Compute statistics per speaker
    f0_stats = {}
    for speaker_id, f0_values in speaker_f0_values.items():
        if len(f0_values) > 0:
            f0_array = np.array(f0_values)
            f0_mean = np.float32(np.mean(f0_array))
            f0_std = np.float32(np.std(f0_array))

            # Keep speaker_id as string for JVS
            f0_stats[speaker_id] = {
                'f0_mean': f0_mean,
                'f0_std': f0_std,
                'num_frames': len(f0_array)
            }

    # Create output directory if it doesn't exist
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save results
    torch.save(f0_stats, output_path)
    print(f"F0 statistics saved to {output_path}")
    print(f"Processed {len(f0_stats)} speakers")

    # Print sample results
    print("\nSample F0 statistics:")
    for i, (speaker_id, stats) in enumerate(f0_stats.items()):
        if i >= 5:  # Show first 5 speakers
            break
        print(
            f"Speaker {speaker_id}: mean={stats['f0_mean']:.2f}, "
            f"std={stats['f0_std']:.2f}, frames={stats['num_frames']}"
        )

    return f0_stats


def main():
    """Main function to process JVS data and create speaker dict."""
    parser = argparse.ArgumentParser(
        description='Create ContentVec dictionary with speaker embeddings '
                    'and f0 statistics for JVS corpus',
        usage='python create_contentvec_dict.py -t train.tsv '
              '[--v valid.tsv] --i dataset_dir -o output.dict '
              '[--train_only] [--create_f0_stats]'
    )
    parser.add_argument('-t', '--train_tsv', type=Path,
                        help='Input train TSV file', required=True)
    parser.add_argument('-v', '--valid_tsv', type=Path,
                        help='Input valid TSV file (optional)',
                        required=False, default=None)
    parser.add_argument('-i', '--input', type=Path,
                        help='JVS dataset root directory',
                        required=True)
    parser.add_argument('-o', '--output', type=Path,
                        default='spk2info.dict',
                        help='Output dictionary file',
                        required=False)
    parser.add_argument('--train_only', action='store_true',
                        help='Output all speaker data under "train" key only')
    parser.add_argument('--create_f0_stats', action='store_true',
                        help='Also create F0 statistics file')
    parser.add_argument('--f0_stats_output', type=Path,
                        default='f0_stats_jvs.th',
                        help='Output path for F0 statistics file')
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Sample rate for F0 extraction')
    parser.add_argument('--hop_length', type=int, default=160,
                        help='Hop length for F0 extraction')

    args = parser.parse_args()

    # Validate input files
    if not args.train_tsv.exists():
        raise FileNotFoundError(f"Train TSV file not found: "
                                f"{args.train_tsv}")

    if args.valid_tsv is not None and not args.valid_tsv.exists():
        raise FileNotFoundError(f"Valid TSV file not found: "
                                f"{args.valid_tsv}")

    if not args.input.exists():
        raise FileNotFoundError(f"Dataset directory not found: "
                                f"{args.input}")

    gender_f0_file = args.input / 'gender_f0range.txt'
    if not gender_f0_file.exists():
        raise FileNotFoundError(f"gender_f0range.txt not found: "
                                f"{gender_f0_file}")

    print("Loading JVS speaker metadata...")
    speaker_info = load_jvs_speaker_metadata(gender_f0_file)
    print(f"Loaded info for {len(speaker_info)} speakers")

    # Print sample speaker info
    print("Sample speaker information:")
    for i, (speaker_id, (gender, f0_min, f0_max)) in enumerate(speaker_info.items()):
        if i >= 3:
            break
        print(f"  {speaker_id}: {gender}, f0_range=[{f0_min}, {f0_max}]")

    print("\nProcessing TSV files with unified extraction...")
    speaker_data, speaker_f0_values = process_tsv_files_unified(
        args.train_tsv, args.valid_tsv, args.input, speaker_info,
        create_f0_stats=args.create_f0_stats,
        sample_rate=args.sample_rate,
        hop_length=args.hop_length
    )

    train_speaker_count = len(speaker_data['train'])
    valid_speaker_count = len(speaker_data['valid'])

    print(f"Processed data for train: {train_speaker_count} speakers")
    if args.valid_tsv is not None:
        print(f"Processed data for valid: {valid_speaker_count} speakers")

    # Create F0 statistics file if requested
    if args.create_f0_stats and speaker_f0_values:
        print("\nCreating F0 statistics file...")
        create_f0_stats_from_collected_data(speaker_f0_values,
                                            args.f0_stats_output)
        print()

    print("Calculating speaker averages...")
    speaker_averages = calculate_speaker_averages(
        speaker_data,
        speaker_info,
        train_only=args.train_only
    )

    if args.train_only:
        total_speakers = len(speaker_averages['train'])
        print(
            f"Generated averages for all speakers under 'train' key: "
            f"{total_speakers} speakers"
        )
    else:
        print(
            f"Generated averages for train: "
            f"{len(speaker_averages['train'])} speakers"
        )
        if args.valid_tsv is not None:
            print(
                f"Generated averages for valid: "
                f"{len(speaker_averages['valid'])} speakers"
            )

    # Save results
    with open(args.output, 'wb') as f:
        pickle.dump(speaker_averages, f)

    print(f"Speaker dictionary saved to: {args.output}")

    # Print sample output
    if args.train_only:
        # Show sample from combined train data
        if speaker_averages['train']:
            sample_speakers = list(speaker_averages['train'].keys())[:2]
            print("\nSample speakers (all data under 'train' key):")
            for speaker_id in sample_speakers:
                embedding, (f0_min, f0_max,
                            f0_avg) = speaker_averages['train'][speaker_id]
                print(f"  Speaker {speaker_id}:")
                print(f"    Embedding shape: {embedding.shape}")
                print(f"    f0_min: {f0_min}")
                print(f"    f0_max: {f0_max}")
                print(f"    f0_avg: {f0_avg:.2f}")
    else:
        # Show sample from separate train/valid data
        for split in ['train', 'valid']:
            if speaker_averages[split]:
                sample_speakers = list(speaker_averages[split].keys())[:2]
                print(f"\nSample {split} speakers:")
                for speaker_id in sample_speakers:
                    embedding, (f0_min, f0_max,
                                f0_avg) = speaker_averages[split][speaker_id]
                    print(f"  Speaker {speaker_id}:")
                    print(f"    Embedding shape: {embedding.shape}")
                    print(f"    f0_min: {f0_min}")
                    print(f"    f0_max: {f0_max}")
                    print(f"    f0_avg: {f0_avg:.2f}")


if __name__ == "__main__":
    main()
