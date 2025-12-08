"""
Find the best checkpoint based on cosine similarity using speaker embeddings
from dictionary for JVS corpus.
If mapping_table is not provided, looks for mapping_table.txt in each
checkpoint directory.

Copyright (c) Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import os
import re
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
import argparse
import json
import pickle
import torchaudio
from torchaudio.compliance import kaldi
from resemblyzer import VoiceEncoder, preprocess_wav


def load_resemblyzer_encoder():
    """
    Load Resemblyzer voice encoder.

    Returns
    -------
    VoiceEncoder
        Pretrained voice encoder from Resemblyzer.
    """
    encoder = VoiceEncoder()
    return encoder


def load_xvector_encoder():
    """
    Load Resemblyzer voice encoder.

    Returns
    -------
    object
        Pretrained xvector encoder.
    """
    encoder = torch.hub.load(
        "sarulab-speech/xvector_jtubespeech",
        "xvector",
        trust_repo=True
    )
    return encoder


def load_speaker_dict(dict_path):
    """
    Load speaker embeddings dictionary.

    Parameters
    ----------
    dict_path : str or Path
        Path to the speaker dictionary file.

    Returns
    -------
    dict
        Dictionary containing speaker embeddings.
    """
    with open(dict_path, 'rb') as f:
        speaker_dict = pickle.load(f)
    return speaker_dict


def load_mapping_table(mapping_path):
    """
    Load speaker ID mapping table.

    Parameters
    ----------
    mapping_path : str or Path
        Path to the mapping table file.

    Returns
    -------
    dict
        Dictionary mapping train speaker IDs to dev speaker IDs.
    """
    if not os.path.exists(mapping_path):
        print(
            f"Warning: Mapping table {mapping_path} not found, "
            f"using identity mapping"
        )
        return {}

    mapping = {}
    try:
        with open(mapping_path, 'r') as f:
            # Skip header line
            next(f)
            for line in f:
                line = line.strip()
                if line:
                    train_id, dev_id = line.split('\t')
                    mapping[train_id] = dev_id
    except Exception as e:
        print(f"Error loading mapping table {mapping_path}: {e}")
        print("Using identity mapping")
        return {}

    return mapping


def extract_xvector_features(audio_path, encoder):
    """
    Extract speaker embedding from audio file using Resemblyzer.

    Parameters
    ----------
    audio_path : str
        Path to the audio file.
    encoder : object
        Xvector encoder.

    Returns
    -------
    torch.Tensor or None
        Speaker embedding or None if extraction fails.
    """
    try:
        wav, sr = torchaudio.load(audio_path)
        mfcc = kaldi.mfcc(wav, num_ceps=24, num_mel_bins=24)
        mfcc = mfcc.unsqueeze(0)
        xvector = encoder.vectorize(mfcc)
        embedding = xvector.to("cpu").detach()[0]

        return embedding
    except Exception as e:
        raise RuntimeError(f"Error processing {audio_path}: {e}")


def extract_resemblyzer_features(audio_path, encoder):
    """
    Extract speaker embedding from audio file using Resemblyzer.

    Parameters
    ----------
    audio_path : str
        Path to the audio file.
    encoder : VoiceEncoder
        Resemblyzer voice encoder.

    Returns
    -------
    torch.Tensor or None
        Speaker embedding or None if extraction fails.
    """
    try:
        wav = preprocess_wav(audio_path)
        embedding = encoder.embed_utterance(wav)
        return torch.tensor(embedding, dtype=torch.float32)
    except Exception as e:
        raise RuntimeError(f"Error processing {audio_path}: {e}")


def extract_speaker_id_from_jvs_path(file_path):
    """
    Extract speaker ID from JVS file path.

    Parameters
    ----------
    file_path : str
        File path in format: g_<ckpt_id>/<speaker_id>/<subset>/wav24kHz16bit/<utterance_id>.wav

    Returns
    -------
    str or None
        Speaker ID (e.g., 'jvs001') or None if extraction fails.
    """
    # Pattern to match JVS structure: g_<ckpt_id>/<speaker_id>/<subset>/wav24kHz16bit/<utterance_id>.wav
    pattern = r'g_\d+/(jvs\d{3})/[^/]+/wav24kHz16bit/[^/]+\.wav'
    match = re.search(pattern, file_path)

    if match:
        return match.group(1)

    # Alternative pattern if path doesn't start with g_
    pattern2 = r'(jvs\d{3})/[^/]+/wav24kHz16bit/[^/]+\.wav'
    match2 = re.search(pattern2, file_path)

    if match2:
        return match2.group(1)

    # Alternative pattern if path doesn't start with g_ and lacks wav24kHz16bit
    pattern3 = r'(jvs\d{3})/[^/]+\.wav'
    match3 = re.search(pattern3, file_path)

    if match3:
        return match3.group(1)

    return None


def get_speaker_files(checkpoint_dir):
    """
    Get generated audio files per speaker in checkpoint directory for JVS corpus.

    Parameters
    ----------
    checkpoint_dir : str
        Path to checkpoint directory containing audio files in JVS structure.

    Returns
    -------
    dict
        Dictionary mapping speaker_id to list of generated file paths.
    """
    speaker_files = defaultdict(list)

    # Walk through the directory structure to find all .wav files
    for root, dirs, files in os.walk(checkpoint_dir):
        for filename in files:
            if filename.endswith('.wav'):
                file_path = os.path.join(root, filename)
                # Extract speaker ID from the path
                speaker_id = extract_speaker_id_from_jvs_path(file_path)

                if speaker_id:
                    speaker_files[speaker_id].append(file_path)
                else:
                    print(
                        f"Warning: Could not extract speaker ID from {file_path}")

    return speaker_files


def calculate_average_speaker_embedding(audio_files, encoder):
    """
    Calculate average speaker embedding from multiple audio files.

    Parameters
    ----------
    audio_files : list
        List of audio file paths for the same speaker.
    encoder : VoiceEncoder
        Resemblyzer voice encoder.

    Returns
    -------
    torch.Tensor or None
        Average speaker embedding or None if calculation fails.
    """
    embeddings = []

    for audio_file in audio_files:
        # embedding = extract_resemblyzer_features(audio_file, encoder)
        embedding = extract_xvector_features(audio_file, encoder)
        if embedding is not None:
            embeddings.append(embedding)

    if embeddings:
        # Stack embeddings and compute mean
        stacked_embeddings = torch.stack(embeddings)
        avg_embedding = torch.mean(stacked_embeddings, dim=0)
        return avg_embedding

    return None


def get_reference_embedding(speaker_id, speaker_dict, mapping_table):
    """
    Get reference speaker embedding from dictionary.

    Parameters
    ----------
    speaker_id : str
        Speaker ID from generated audio file (e.g., 'jvs001').
    speaker_dict : dict
        Dictionary containing speaker embeddings.
    mapping_table : dict
        Mapping from train speaker IDs to dev speaker IDs.

    Returns
    -------
    torch.Tensor or None
        Reference speaker embedding or None if not found.
    """
    try:
        # Map train speaker ID to dev speaker ID if mapping exists
        if speaker_id in mapping_table:
            target_speaker_id = mapping_table[speaker_id]
        else:
            target_speaker_id = speaker_id

        # Try to get embedding from specified split
        split_data = speaker_dict.get("train", {})
        if target_speaker_id in split_data:
            embedding_data = split_data[target_speaker_id]
            embedding = embedding_data[0]

            # Convert to tensor if needed
            if not isinstance(embedding, torch.Tensor):
                embedding = torch.tensor(embedding, dtype=torch.float32)

            return embedding

        return None
    except Exception as e:
        raise RuntimeError(
            f"Error getting reference embedding for speaker "
            f"{speaker_id}: {e}"
        )


def calculate_cosine_similarity(avg_embedding, ref_embedding):
    """
    Calculate cosine similarity between average speaker embedding and
    reference embedding.

    Parameters
    ----------
    avg_embedding : torch.Tensor
        Average speaker embedding from generated audio files.
    ref_embedding : torch.Tensor
        Reference speaker embedding.

    Returns
    -------
    float or None
        Cosine similarity score or None if calculation fails.
    """
    if avg_embedding is not None and ref_embedding is not None:
        # Ensure embeddings have same shape
        assert avg_embedding.shape == ref_embedding.shape, (
            f"Embedding shape mismatch - "
            f"avg: {avg_embedding.shape}, "
            f"ref: {ref_embedding.shape}"
        )

        # Calculate cosine similarity using PyTorch
        similarity = F.cosine_similarity(
            avg_embedding.unsqueeze(0),
            ref_embedding.unsqueeze(0),
            dim=1
        ).item()
    return similarity


def evaluate_checkpoint(checkpoint_dir, encoder, speaker_dict,
                        mapping_table):
    """
    Calculate average cosine similarity for a checkpoint.

    Parameters
    ----------
    checkpoint_dir : str
        Path to checkpoint directory.
    encoder : VoiceEncoder
        Resemblyzer voice encoder.
    speaker_dict : dict
        Dictionary containing speaker embeddings.
    mapping_table : dict
        Mapping from train speaker IDs to dev speaker IDs.

    Returns
    -------
    tuple
        (average_similarity, num_speakers, speaker_similarities)
    """
    speaker_files = get_speaker_files(checkpoint_dir)
    similarities = []
    speaker_similarities = {}

    if not speaker_files:
        print(f"  No speaker files found in {checkpoint_dir}")
        return 0.0, 0, {}

    for speaker_id, gen_files in speaker_files.items():
        print(
            f"  Processing speaker {speaker_id} "
            f"({len(gen_files)} files)..."
        )

        # Calculate average embedding for all files of this speaker
        avg_embedding = calculate_average_speaker_embedding(
            gen_files, encoder
        )

        # Get reference embedding
        ref_embedding = get_reference_embedding(
            speaker_id, speaker_dict, mapping_table
        )

        if avg_embedding is not None and ref_embedding is not None:
            similarity = calculate_cosine_similarity(
                avg_embedding, ref_embedding
            )
            if similarity is not None:
                similarities.append(similarity)
                speaker_similarities[speaker_id] = similarity
                print(f"    Speaker {speaker_id}: {similarity:.4f}")
            else:
                print(
                    f"    Speaker {speaker_id}: "
                    f"Failed to calculate similarity"
                )
        else:
            if avg_embedding is None:
                print(
                    f"    Speaker {speaker_id}: "
                    f"Failed to calculate average embedding"
                )
            if ref_embedding is None:
                print(
                    f"    Speaker {speaker_id}: "
                    f"No reference embedding found"
                )

    if similarities:
        avg_similarity = sum(similarities) / len(similarities)
        return avg_similarity, len(similarities), speaker_similarities
    else:
        raise RuntimeError(
            f"No valid similarities calculated for checkpoint "
            f"{checkpoint_dir}"
        )


def find_best_checkpoint(base_dir, speaker_dict_path, mapping_table_path):
    """
    Find the best checkpoint based on average cosine similarity.

    Parameters
    ----------
    base_dir : str
        Base directory containing checkpoint subdirectories.
    speaker_dict_path : str
        Path to speaker embeddings dictionary.
    mapping_table_path : str or None
        Path to speaker ID mapping table. If None, will look for
        mapping_table.txt in each checkpoint directory.

    Returns
    -------
    tuple
        (best_checkpoint, best_score, all_results)
    """
    print("Loading Resemblyzer voice encoder...")
    # encoder = load_resemblyzer_encoder()
    encoder = load_xvector_encoder()
    print("Voice encoder loaded successfully")

    print("Loading speaker embeddings dictionary...")
    speaker_dict = load_speaker_dict(speaker_dict_path)

    checkpoint_dirs = []

    # Find all checkpoint directories (looking for g_* pattern)
    for item in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item)
        if os.path.isdir(item_path) and item.startswith('g_'):
            checkpoint_dirs.append(item)
        elif os.path.isdir(item_path) and item.startswith('jvs'):
            checkpoint_dirs.append(item)

    if not checkpoint_dirs:
        print("No checkpoint directories found! Looking for directories starting with 'g_' or 'jvs'.")
        return None, 0.0, {}

    # Sort checkpoint directories by name
    checkpoint_dirs.sort()

    results = {}
    best_checkpoint = None
    best_score = -1.0

    print(f"Found {len(checkpoint_dirs)} checkpoint directories")
    print("Evaluating checkpoints...")
    print("-" * 50)

    for checkpoint_name in checkpoint_dirs:
        checkpoint_path = os.path.join(base_dir, checkpoint_name)
        print(f"Evaluating {checkpoint_name}:")

        # Determine mapping table path for this checkpoint
        if mapping_table_path is not None:
            # Use explicitly provided mapping table
            current_mapping_path = mapping_table_path
            print(f"  Using provided mapping table: {mapping_table_path}")
        else:
            # Look for mapping_table.txt in checkpoint directory
            current_mapping_path = os.path.join(
                checkpoint_path, "mapping_table.txt"
            )
            print(f"  Looking for mapping table: {current_mapping_path}")

        # Load mapping table for this checkpoint
        mapping_table = load_mapping_table(current_mapping_path)
        if mapping_table:
            print(f"  Loaded {len(mapping_table)} speaker ID mappings")
        else:
            print("  Using identity mapping (no mapping table found)")

        avg_sim, num_speakers, speaker_sims = evaluate_checkpoint(
            checkpoint_path, encoder, speaker_dict, mapping_table
        )

        results[checkpoint_name] = {
            'average_similarity': avg_sim,
            'num_speakers': num_speakers,
            'speaker_similarities': speaker_sims
        }

        print(
            f"  Average similarity: {avg_sim:.4f} "
            f"({num_speakers} speakers)"
        )

        if avg_sim > best_score:
            best_score = avg_sim
            best_checkpoint = checkpoint_name

        print()

    return best_checkpoint, best_score, results


def main():
    """Main function to run the checkpoint evaluation for JVS corpus."""
    parser = argparse.ArgumentParser(
        usage='python find_best_ckpt_jvs.py <base_dir> '
              '--speaker_dict <dict_file> '
              '[--mapping_table <mapping_file>]',
        description='Find best checkpoint based on cosine similarity using '
                    'speaker embeddings from dictionary for JVS corpus. '
                    'If mapping_table is not provided, looks for mapping_table.txt in each '
                    'checkpoint directory.'
    )
    parser.add_argument(
        'base_dir',
        type=Path,
        help='Base directory containing checkpoint subdirectories (g_*)'
    )
    parser.add_argument(
        '--speaker_dict',
        type=Path,
        required=True,
        help='Path to speaker embeddings dictionary file'
    )
    parser.add_argument(
        '--mapping_table',
        type=Path,
        required=False,
        help='Path to speaker ID mapping table file (optional, '
             'defaults to mapping_table.txt in each checkpoint directory)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=False,
        help='Output file to save detailed results (optional)'
    )

    args = parser.parse_args()

    if not os.path.exists(args.base_dir):
        print(f"Error: Directory {args.base_dir} does not exist!")
        return

    if not os.path.exists(args.speaker_dict):
        print(
            f"Error: Speaker dictionary {args.speaker_dict} "
            f"does not exist!"
        )
        return

    if args.mapping_table is not None and not os.path.exists(
            args.mapping_table):
        print(
            f"Error: Mapping table {args.mapping_table} "
            f"does not exist!"
        )
        return

    best_checkpoint, best_score, all_results = find_best_checkpoint(
        args.base_dir, args.speaker_dict, args.mapping_table
    )

    if best_checkpoint:
        print("=" * 50)
        print(f"Best checkpoint: {best_checkpoint}")
        print(f"Best average cosine similarity: {best_score:.4f}")
        print("=" * 50)

        # Save detailed results if output file specified
        if args.output:
            # Create output data with best checkpoint information
            output_data = {
                "best_ckpt": best_checkpoint,
                "best_score": best_score,
                "checkpoints": all_results
            }

            with open(args.output, 'w') as f:
                json.dump(output_data, f, indent=2)
            print(f"Detailed results saved to {args.output}")

    else:
        print("No valid checkpoints found!")


if __name__ == "__main__":
    main()
