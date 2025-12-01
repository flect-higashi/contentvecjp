# Adopted from https://github.com/facebookresearch/speech-resynthesis/inference.py
# Licensed under the Attribution-NonCommercial 4.0 International found in the
# https://github.com/facebookresearch/speech-resynthesis/blob/main/LICENSE
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
# Adapted from https://github.com/jik876/hifi-gan
#
# Modification Copyright 2025 Sho Higashi


from scipy.io.wavfile import write
import torch
import numpy as np
import librosa
import argparse
import glob
import json
import os
import random
import sys
import time
from multiprocessing import Manager, Pool
from pathlib import Path

from utils import AttrDict
from dataset import CodeDataset, parse_manifest, mel_spectrogram, MAX_WAV_VALUE  # noqa
from models import CodeGenerator  # noqa

h = None
device = None


def stream(message):
    sys.stdout.write(f"\r{message}")


def progbar(i, n, size=16):
    done = (i * size) // n
    bar = ''
    for i in range(size):
        bar += '█' if i <= done else '░'
    return bar


def load_checkpoint(filepath):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(
        filepath, map_location='cpu', weights_only=False)
    print("Complete.")
    return checkpoint_dict


def get_mel(x):
    return mel_spectrogram(x, h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size, h.fmin, h.fmax)


def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '*')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return ''
    return sorted(cp_list)[-1]


def scan_all_checkpoints(cp_dir, prefix):
    """
    Scan for all checkpoints with given prefix in directory.

    Parameters
    ----------
    cp_dir : str
        Directory to scan for checkpoints.
    prefix : str
        Prefix of checkpoint files to find.

    Returns
    -------
    list
        Sorted list of all checkpoint files found.
    """
    pattern = os.path.join(cp_dir, prefix + '*')
    cp_list = glob.glob(pattern)
    # use only later checkpoints
    return sorted(cp_list)[int(min(20, len(cp_list) // 2)):]


def get_checkpoint_name(checkpoint_path):
    """
    Extract checkpoint name from path for directory naming.

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file.

    Returns
    -------
    str
        Checkpoint name suitable for directory naming.
    """
    basename = os.path.basename(checkpoint_path)
    # Remove file extension if present
    name = os.path.splitext(basename)[0]
    return name


def generate(h, generator, code):
    start = time.time()
    y_g_hat = generator(**code)
    if type(y_g_hat) is tuple:
        y_g_hat = y_g_hat[0]
    rtf = (time.time() - start) / (y_g_hat.shape[-1] / h.sampling_rate)
    audio = y_g_hat.squeeze()
    audio = audio * MAX_WAV_VALUE
    audio = audio.cpu().numpy().astype('int16')
    return audio, rtf


def init_worker(queue, arguments, checkpoint_path=None):
    import logging
    logging.getLogger().handlers = []

    global generator
    global f0_stats
    global spkrs_emb
    global dataset
    global spkr_dataset
    global idx
    global device
    global a
    global h
    global spkrs

    a = arguments
    idx = queue.get()

    # Fix device assignment - handle limited GPU availability
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        if num_gpus > 0:
            # Use modulo to cycle through available GPUs
            device_id = idx % num_gpus
            device = torch.device(f'cuda:{device_id}')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device('cpu')

    # Use specified config file or derive from checkpoint file
    if a.config_file:
        config_file = a.config_file
    elif os.path.isdir(a.checkpoint_file):
        config_file = os.path.join(a.checkpoint_file, 'config.json')
    else:
        config_file = os.path.join(os.path.split(
            a.checkpoint_file)[0], 'config.json')

    with open(config_file) as f:
        data = f.read()
    json_config = json.loads(data)
    h = AttrDict(json_config)

    generator = CodeGenerator(h).to(device)

    # Use specific checkpoint if provided, otherwise use default logic
    if checkpoint_path:
        cp_g = checkpoint_path
    elif os.path.isdir(a.checkpoint_file):
        cp_g = scan_checkpoint(a.checkpoint_file, 'g_')
    else:
        cp_g = a.checkpoint_file

    state_dict_g = load_checkpoint(cp_g)
    generator.load_state_dict(state_dict_g['generator'])

    if a.code_file is not None:
        dataset = [x.strip().split('|') for x in open(a.code_file).readlines()]

        def parse_code(c):
            c = [int(v) for v in c.split(" ")]
            return [torch.LongTensor(c).numpy()]

        dataset = [(parse_code(x[1]), None, x[0], None) for x in dataset]
    else:
        file_list = parse_manifest(a.input_code_file)
        dataset = CodeDataset(file_list, -1, h.code_hop_size, h.n_fft, h.num_mels, h.hop_size, h.win_size,
                              h.sampling_rate, h.fmin, h.fmax, n_cache_reuse=0, fmax_loss=h.fmax_for_loss, device=device,
                              f0=h.get('f0', None), multispkr=h.get('multispkr', None),
                              f0_stats=h.get('f0_stats', None), f0_normalize=h.get('f0_normalize', False),
                              f0_feats=h.get('f0_feats', False), f0_median=h.get('f0_median', False),
                              f0_interp=h.get('f0_interp', False), vqvae=h.get('code_vq_params', False),
                              pad=a.pad, spk_emb=h.get('spk_emb', None))

    if a.unseen_f0:
        dataset.f0_stats = torch.load(
            a.unseen_f0, map_location='cpu', weights_only=False)

    os.makedirs(a.output_dir, exist_ok=True)

    if h.get('multispkr', None):
        spkrs = random.sample(range(len(dataset.id_to_spkr)),
                              k=min(5, len(dataset.id_to_spkr)))

    if a.f0_stats and h.get('f0', None) is not None:
        f0_stats = torch.load(
            a.f0_stats, map_location='cpu', weights_only=False)

    generator.eval()
    generator.remove_weight_norm()

    # fix seed
    seed = 52 + idx
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_librispeech_relative_path(filepath, librispeech_root):
    """
    Extract the relative path from LibriSpeech root for a given file path.

    Parameters
    ----------
    filepath : str
        Full path to the audio file
    librispeech_root : str
        Root directory of LibriSpeech dataset

    Returns
    -------
    str
        Relative path from LibriSpeech root, or None if not found
    """
    try:
        filepath = os.path.abspath(filepath)
        librispeech_root = os.path.abspath(librispeech_root)

        if filepath.startswith(librispeech_root):
            relative_path = os.path.relpath(filepath, librispeech_root)
            return relative_path
    except Exception:
        pass
    return None


def extract_librispeech_path_from_manifest(filename, manifest_root):
    """
    Extract LibriSpeech-style path from manifest filename.

    Parameters
    ----------
    filename : str
        Filename from manifest (relative path)
    manifest_root : str
        Root directory specified in manifest file

    Returns
    -------
    str
        Relative path suitable for LibriSpeech structure
    """
    # If filename is already a relative path with LibriSpeech structure
    if '/' in filename:
        parts = filename.split('/')
        # Look for LibriSpeech subset pattern
        for i, part in enumerate(parts):
            if part.startswith(('train-', 'dev-', 'test-')):
                return '/'.join(parts[i:])

    # Fallback: try to construct from manifest_root + filename
    full_path = os.path.join(manifest_root, filename)

    # Try to find LibriSpeech root by looking for subset directories
    current_path = full_path
    while current_path != os.path.dirname(current_path):
        parent = os.path.dirname(current_path)
        basename = os.path.basename(current_path)

        if basename.startswith(('train-', 'dev-', 'test-')):
            return os.path.relpath(full_path, parent)
        current_path = parent

    return filename


def get_jvs_relative_path(filepath, jvs_root):
    """
    Extract the relative path from JVS root for a given file path.

    Parameters
    ----------
    filepath : str
        Full path to the audio file
    jvs_root : str
        Root directory of JVS dataset

    Returns
    -------
    str
        Relative path from JVS root, or None if not found
    """
    try:
        filepath = os.path.abspath(filepath)
        jvs_root = os.path.abspath(jvs_root)

        if filepath.startswith(jvs_root):
            relative_path = os.path.relpath(filepath, jvs_root)
            return relative_path
    except Exception:
        pass
    return None


def extract_jvs_path_from_manifest(filename, manifest_root):
    """
    Extract JVS-style path from manifest filename.

    Parameters
    ----------
    filename : str
        Filename from manifest (relative path)
    manifest_root : str
        Root directory specified in manifest file

    Returns
    -------
    str
        Relative path suitable for JVS structure
    """
    # If filename is already a relative path with JVS structure
    if '/' in filename:
        parts = filename.split('/')
        # Look for JVS speaker pattern (jvs001, jvs002, etc.)
        for i, part in enumerate(parts):
            if part.startswith('jvs') and len(part) == 6 and part[3:].isdigit():
                return '/'.join(parts[i:])

    # Fallback: try to construct from manifest_root + filename
    full_path = os.path.join(manifest_root, filename)

    # Try to find JVS root by looking for speaker directories
    current_path = full_path
    while current_path != os.path.dirname(current_path):
        parent = os.path.dirname(current_path)
        basename = os.path.basename(current_path)

        if basename.startswith('jvs') and len(basename) == 6 and basename[3:].isdigit():
            return os.path.relpath(full_path, parent)
        current_path = parent

    return filename


@torch.no_grad()
def inference(item_index):
    code, gt_audio, filename, _ = dataset[item_index]
    code = {k: torch.from_numpy(v).to(device).unsqueeze(0)
            for k, v in code.items()}

    # Determine output filename based on keep_path settings
    if a.keep_path_libri or a.keep_path_jvs:
        if a.keep_path_libri:
            # Extract LibriSpeech relative path
            if hasattr(dataset, 'base_path') and dataset.base_path:
                # For manifest-based datasets
                librispeech_rel_path = extract_librispeech_path_from_manifest(
                    filename, dataset.base_path)
            else:
                # Try to extract from absolute path
                librispeech_rel_path = filename
                # Remove leading slash if present
                if librispeech_rel_path.startswith('/'):
                    # Find LibriSpeech subset in path
                    parts = librispeech_rel_path.split('/')
                    for i, part in enumerate(parts):
                        if part.startswith(('train-', 'dev-', 'test-')):
                            librispeech_rel_path = '/'.join(parts[i:])
                            break

            # Create output path preserving LibriSpeech directory structure
            output_rel_path = os.path.splitext(
                librispeech_rel_path)[0] + '.flac'
            output_file = os.path.join(a.output_dir, output_rel_path)

        elif a.keep_path_jvs:
            # Extract JVS relative path
            if hasattr(dataset, 'base_path') and dataset.base_path:
                # For manifest-based datasets
                jvs_rel_path = extract_jvs_path_from_manifest(
                    filename, dataset.base_path)
            else:
                # Try to extract from absolute path
                jvs_rel_path = filename
                # Remove leading slash if present
                if jvs_rel_path.startswith('/'):
                    # Find JVS speaker in path
                    parts = jvs_rel_path.split('/')
                    for i, part in enumerate(parts):
                        if part.startswith('jvs') and len(part) == 6 and part[3:].isdigit():
                            jvs_rel_path = '/'.join(parts[i:])
                            break

            # Create output path preserving JVS directory structure
            output_rel_path = os.path.splitext(jvs_rel_path)[0] + '.wav'
            output_file = os.path.join(a.output_dir, output_rel_path)

        # Create directory structure
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        fname_out_name = os.path.splitext(os.path.basename(output_file))[0]
    else:
        # Original behavior
        if a.parts:
            parts = Path(filename).parts
            fname_out_name = '_'.join(parts[-3:])[:-4]
        else:
            fname_out_name = Path(filename).stem

        output_file = os.path.join(a.output_dir, fname_out_name + '_gen.wav')

    if h.get('f0_vq_params', None) or h.get('f0_quantizer', None):
        to_remove = gt_audio.shape[-1] % (16 * 80)
        assert to_remove % h['code_hop_size'] == 0

        if to_remove != 0:
            to_remove_code = to_remove // h['code_hop_size']
            to_remove_f0 = to_remove // 80

            gt_audio = gt_audio[:-to_remove]
            code['code'] = code['code'][..., :-to_remove_code]
            code['f0'] = code['f0'][..., :-to_remove_f0]

    new_code = dict(code)
    if 'f0' in new_code:
        del new_code['f0']
        new_code['f0'] = code['f0']

    audio, rtf = generate(h, generator, new_code)

    # Generate main output file
    if a.keep_path_libri or a.keep_path_jvs:
        final_output_file = output_file
    else:
        final_output_file = os.path.join(
            a.output_dir, fname_out_name + '_gen.wav')

    audio = librosa.util.normalize(audio.astype(np.float32))
    write(final_output_file, h.sampling_rate, audio)

    # Voice conversion outputs (if enabled)
    if h.get('multispkr', None) and a.vc:
        if a.random_speakers:
            local_spkrs = random.sample(
                range(len(dataset.id_to_spkr)), k=min(5, len(dataset.id_to_spkr)))
        else:
            local_spkrs = spkrs

        for spkr_i, k in enumerate(local_spkrs):
            code['spkr'].fill_(k)

            if a.f0_stats and h.get('f0', None) is not None and not h.get('f0_normalize', False):
                spkr = k
                f0 = code['f0'].clone()

                ii = (f0 != 0)
                mean_, std_ = f0[ii].mean(), f0[ii].std()
                if spkr not in f0_stats:
                    new_mean_, new_std_ = f0_stats['f0_mean'], f0_stats['f0_std']
                else:
                    new_mean_, new_std_ = f0_stats[spkr]['f0_mean'], f0_stats[spkr]['f0_std']

                f0[ii] -= mean_
                f0[ii] /= std_
                f0[ii] *= new_std_
                f0[ii] += new_mean_
                code['f0'] = f0

            if h.get('f0_feats', False):
                f0_stats_ = torch.load(
                    h["f0_stats"], map_location='cpu', weights_only=False)
                if k not in f0_stats_:
                    mean = f0_stats_['f0_mean']
                    std = f0_stats_['f0_std']
                else:
                    mean = f0_stats_[k]['f0_mean']
                    std = f0_stats_[k]['f0_std']
                code['f0_stats'] = torch.FloatTensor(
                    [mean, std]).view(1, -1).to(device)

            audio, rtf = generate(h, generator, code)

            # Voice conversion output files
            if a.keep_path_libri or a.keep_path_jvs:
                # Create speaker-specific filename preserving directory structure
                base_dir = os.path.dirname(final_output_file)
                base_name = os.path.splitext(
                    os.path.basename(final_output_file))[0]
                vc_output_file = os.path.join(
                    base_dir, f'{base_name}_{k}.flac')
            else:
                vc_output_file = os.path.join(
                    a.output_dir, fname_out_name + f'_{k}_gen.wav')

            audio = librosa.util.normalize(audio.astype(np.float32))
            write(vc_output_file, h.sampling_rate, audio)


def run_inference_for_checkpoint(checkpoint_path, base_args):
    """
    Run inference for a specific checkpoint.

    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file.
    base_args : argparse.Namespace
        Base arguments for inference.
    """
    # Create checkpoint-specific output directory
    checkpoint_name = get_checkpoint_name(checkpoint_path)

    if base_args.keep_path_libri or base_args.keep_path_jvs:
        # When keeping path, use checkpoint name as subdirectory
        checkpoint_output_dir = os.path.join(
            base_args.output_dir, checkpoint_name)
    else:
        checkpoint_output_dir = os.path.join(
            base_args.output_dir, checkpoint_name)

    os.makedirs(checkpoint_output_dir, exist_ok=True)

    # Create a copy of args with modified output directory
    args_copy = argparse.Namespace(**vars(base_args))
    args_copy.output_dir = checkpoint_output_dir
    args_copy.checkpoint_file = checkpoint_path

    print(f"\nRunning inference for checkpoint: {checkpoint_name}")
    print(f"Output directory: {checkpoint_output_dir}")
    if base_args.keep_path_libri:
        print("Preserving LibriSpeech directory structure")
    elif base_args.keep_path_jvs:
        print("Preserving JVS directory structure")

    # Determine number of workers based on available hardware
    num_workers = base_args.num_workers

    # Set up multiprocessing for this checkpoint
    ids = list(range(num_workers))
    manager = Manager()
    idQueue = manager.Queue()
    for i in ids:
        idQueue.put(i)

    # Load dataset configuration
    if args_copy.config_file:
        config_file = args_copy.config_file
    elif os.path.isdir(args_copy.checkpoint_file):
        config_file = os.path.join(args_copy.checkpoint_file, 'config.json')
    else:
        config_file = os.path.join(os.path.split(
            args_copy.checkpoint_file)[0], 'config.json')

    with open(config_file) as f:
        data = f.read()
    json_config = json.loads(data)
    h = AttrDict(json_config)

    if args_copy.code_file is not None:
        dataset = [x.strip().split('|')
                   for x in open(args_copy.code_file).readlines()]

        def parse_code(c):
            c = [int(v) for v in c.split(" ")]
            return [torch.LongTensor(c).numpy()]

        dataset = [(parse_code(x[1]), None, x[0], None) for x in dataset]
    else:
        file_list = parse_manifest(args_copy.input_code_file)
        dataset = CodeDataset(
            file_list, -1, h.code_hop_size, h.n_fft, h.num_mels,
            h.hop_size, h.win_size, h.sampling_rate, h.fmin, h.fmax,
            n_cache_reuse=0, fmax_loss=h.fmax_for_loss, device="cpu",
            f0=h.get('f0', None), multispkr=h.get('multispkr', None),
            f0_stats=h.get('f0_stats', None),
            f0_normalize=h.get('f0_normalize', False),
            f0_feats=h.get('f0_feats', False),
            f0_median=h.get('f0_median', False),
            f0_interp=h.get('f0_interp', False),
            vqvae=h.get('code_vq_params', False),
            pad=args_copy.pad, spk_emb=h.get('spk_emb', None))

    # Run inference
    if args_copy.debug:
        ids = list(range(1))
        import queue
        idQueue = queue.Queue()
        for i in ids:
            idQueue.put(i)
        init_worker(idQueue, args_copy, checkpoint_path)

        for i in range(0, len(dataset)):
            inference(i)
            bar = progbar(i, len(dataset))
            message = f'{bar} {i}/{len(dataset)} '
            stream(message)
            if args_copy.n != -1 and i > args_copy.n:
                break
    else:
        idx = list(range(len(dataset)))
        random.shuffle(idx)
        with Pool(num_workers, init_worker, (idQueue, args_copy, checkpoint_path)) as pool:
            for i, _ in enumerate(pool.imap(inference, idx), 1):
                bar = progbar(i, len(idx))
                message = f'{bar} {i}/{len(idx)} '
                stream(message)
                if args_copy.n != -1 and i > args_copy.n:
                    break

    print(f"\nCompleted inference for {checkpoint_name}")


def main():
    print('Initializing Inference Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--code_file', default=None)
    parser.add_argument('--input_code_file',
                        default='./datasets/LJSpeech/cpc100/test.txt')
    parser.add_argument('--output_dir', default='generated_files')
    parser.add_argument('--checkpoint_file', required=True)
    parser.add_argument('--config_file', type=str, default=None,
                        help='Path to config.json file. If not specified, '
                             'will be derived from checkpoint_file path.')
    parser.add_argument('--f0-stats', type=Path)
    parser.add_argument('--vc', action='store_true')
    parser.add_argument('--random-speakers', action='store_true')
    parser.add_argument('--pad', default=None, type=int)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--parts', action='store_true')
    parser.add_argument('--unseen-f0', type=Path)
    parser.add_argument('--run-all', action='store_true',
                        help='Run inference on all checkpoints in the '
                             'checkpoint directory')
    parser.add_argument('--keep-path-libri', action='store_true',
                        help='Preserve LibriSpeech directory structure in '
                             'output files')
    parser.add_argument('--keep-path-jvs', action='store_true',
                        help='Preserve JVS directory structure in '
                             'output files')
    parser.add_argument('--num-workers', type=int, default=1,
                        help='Number of worker processes. If not specified, '
                             'will use min(8, num_available_gpus) or 1 for CPU')
    parser.add_argument('-n', type=int, default=10)
    a = parser.parse_args()

    # Ensure only one keep-path option is set
    if a.keep_path_libri and a.keep_path_jvs:
        print(
            "Error: Cannot use both --keep-path-libri and --keep-path-jvs at the same time")
        return

    # Determine number of workers based on available hardware
    num_workers = a.num_workers
    print(f"Using {num_workers} workers")

    seed = 52
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Handle run-all mode
    if a.run_all:
        if not os.path.isdir(a.checkpoint_file):
            print("Error: --run-all requires checkpoint_file to be a directory")
            return

        # Find all generator checkpoints
        all_checkpoints = scan_all_checkpoints(a.checkpoint_file, 'g_')

        if not all_checkpoints:
            print(f"No generator checkpoints found in {a.checkpoint_file}")
            return

        print(f"Found {len(all_checkpoints)} checkpoints:")
        for cp in all_checkpoints:
            print(f"  - {os.path.basename(cp)}")

        if a.keep_path_libri:
            print("Will preserve LibriSpeech directory structure")
        elif a.keep_path_jvs:
            print("Will preserve JVS directory structure")

        # Run inference for each checkpoint
        for checkpoint_path in all_checkpoints:
            run_inference_for_checkpoint(checkpoint_path, a)

        print(
            f"\nCompleted inference for all {len(all_checkpoints)} checkpoints")
        return

    # Original single checkpoint mode
    ids = list(range(num_workers))
    manager = Manager()
    idQueue = manager.Queue()
    for i in ids:
        idQueue.put(i)

    # Use specified config file or derive from checkpoint file
    if a.config_file:
        config_file = a.config_file
    elif os.path.isdir(a.checkpoint_file):
        config_file = os.path.join(a.checkpoint_file, 'config.json')
    else:
        config_file = os.path.join(os.path.split(
            a.checkpoint_file)[0], 'config.json')

    with open(config_file) as f:
        data = f.read()
    json_config = json.loads(data)
    h = AttrDict(json_config)

    if os.path.isdir(a.checkpoint_file):
        cp_g = scan_checkpoint(a.checkpoint_file, 'g_')
    else:
        cp_g = a.checkpoint_file
    if not os.path.isfile(cp_g) or not os.path.exists(cp_g):
        print(f"Didn't find checkpoints for {cp_g}")
        return

    if a.code_file is not None:
        dataset = [x.strip().split('|') for x in open(a.code_file).readlines()]

        def parse_code(c):
            c = [int(v) for v in c.split(" ")]
            return [torch.LongTensor(c).numpy()]

        dataset = [(parse_code(x[1]), None, x[0], None) for x in dataset]
    else:
        file_list = parse_manifest(a.input_code_file)
        dataset = CodeDataset(file_list, -1, h.code_hop_size, h.n_fft, h.num_mels, h.hop_size, h.win_size,
                              h.sampling_rate, h.fmin, h.fmax, n_cache_reuse=0, fmax_loss=h.fmax_for_loss, device="cpu",
                              f0=h.get('f0', None), multispkr=h.get('multispkr', None),
                              f0_stats=h.get('f0_stats', None), f0_normalize=h.get('f0_normalize', False),
                              f0_feats=h.get('f0_feats', False), f0_median=h.get('f0_median', False),
                              f0_interp=h.get('f0_interp', False), vqvae=h.get('code_vq_params', False),
                              pad=a.pad, spk_emb=h.get('spk_emb', None))

    if a.keep_path_libri:
        print("Preserving LibriSpeech directory structure")
    elif a.keep_path_jvs:
        print("Preserving JVS directory structure")

    if a.debug:
        ids = list(range(1))
        import queue
        idQueue = queue.Queue()
        for i in ids:
            idQueue.put(i)
        init_worker(idQueue, a)

        for i in range(0, len(dataset)):
            inference(i)
            bar = progbar(i, len(dataset))
            message = f'{bar} {i}/{len(dataset)} '
            stream(message)
            if a.n != -1 and i > a.n:
                break
    else:
        idx = list(range(len(dataset)))
        random.shuffle(idx)
        with Pool(num_workers, init_worker, (idQueue, a)) as pool:
            for i, _ in enumerate(pool.imap(inference, idx), 1):
                bar = progbar(i, len(idx))
                message = f'{bar} {i}/{len(idx)} '
                stream(message)
                if a.n != -1 and i > a.n:
                    break


if __name__ == '__main__':
    main()
