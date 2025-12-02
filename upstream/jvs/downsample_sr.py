"""
Downsample and pad audio files in a directory, preserving structure.
Also copies text and csv files preserving structure.

Adopted from https://github.com/facebookresearch/speech-resynthesis/script/preprocess.py
Licensed under the Attribution-NonCommercial 4.0 International found in the
https://github.com/facebookresearch/speech-resynthesis/blob/main/LICENSE
Copyright (c) Facebook, Inc. and its affiliates.
All rights reserved.

Modified by Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import argparse
import shutil
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import resampy
import soundfile as sf
import librosa
from tqdm import tqdm


def pad_data(p, src_dir, out_dir, trim=False, pad=False):
    data, sr = sf.read(p)
    if sr != 16000:
        data = resampy.resample(data, sr, 16000)
        sr = 16000

    if trim:
        data, _ = librosa.effects.trim(data, 20)

    if pad:
        if data.shape[0] % 1280 != 0:
            data = np.pad(data, (0, 1280 - data.shape[0] % 1280), mode='constant',
                          constant_values=0)
        assert data.shape[0] % 1280 == 0

    rel_path = p.relative_to(src_dir)
    outpath = out_dir / rel_path
    outpath.parent.mkdir(exist_ok=True, parents=True)
    sf.write(outpath, data, sr)


def copy_file(p, src_dir, out_dir):
    """Copy txt and csv files preserving directory structure."""
    rel_path = p.relative_to(src_dir)
    outpath = out_dir / rel_path
    outpath.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(p, outpath)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--srcdir', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--trim', action='store_true')
    parser.add_argument('--pad', action='store_true')
    parser.add_argument('--postfix', type=str, default='wav')
    args = parser.parse_args()

    src_dir = Path(args.srcdir)
    out_dir = Path(args.outdir)

    # Find audio files
    audio_files = list(src_dir.glob(f'**/*.{args.postfix}'))

    # Find txt and csv files
    txt_files = list(src_dir.glob('**/*.txt'))
    csv_files = list(src_dir.glob('**/*.csv'))
    text_files = txt_files + csv_files

    print(f"Found {len(audio_files)} audio files")
    print(f"Found {len(text_files)} text/csv files")

    # Process audio files
    if audio_files:
        print("Processing audio files...")
        pad_data_ = partial(pad_data, src_dir=src_dir, out_dir=out_dir,
                            trim=args.trim, pad=args.pad)
        with Pool(40) as p:
            list(tqdm(p.imap(pad_data_, audio_files),
                 total=len(audio_files), desc="Audio files"))

    # Copy text files
    if text_files:
        print("Copying text/csv files...")
        copy_file_ = partial(copy_file, src_dir=src_dir, out_dir=out_dir)
        with Pool(40) as p:
            list(tqdm(p.imap(copy_file_, text_files),
                 total=len(text_files), desc="Text files"))

    print("Processing complete!")


if __name__ == '__main__':
    main()
