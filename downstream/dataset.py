"""
JSUT Dataset for downstream tasks.

Copyright (c) 2025 Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
from dataclasses import dataclass
from typing import List, Dict, Any
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torchaudio

from utils import text_to_ids


@dataclass
class JSUTSample:
    """
    Data class for a single JSUT sample.

    Parameters
    ----------
    wav_path : str
        Absolute path to the audio file
    text : str
        Transcript text
    """
    wav_path: str
    text: str


class JSUTDataset(Dataset):
    """
    JSUT Dataset for downstream tasks.

    Manifest format (2 columns, tab-separated):
        <root_path>
        <relative_path>\t<transcript>
        ...

    Example:
        jsut_ver1.1
        basic5000/wav/BASIC5000_0001.wav\tこんにちは。

    Parameters
    ----------
    manifest_path : str
        Path to the manifest TSV file
    char2id : dict
        Character to ID mapping
    sample_rate : int
        Target sample rate for audio (default: 16000)
    """

    def __init__(
        self,
        manifest_path: str,
        char2id: Dict[str, int],
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.manifest_path = manifest_path
        self.char2id = char2id
        self.sample_rate = sample_rate
        self.samples: List[JSUTSample] = []

        with open(manifest_path, "r", encoding="utf-8") as f:
            # Read root path from first line
            root_path = Path(f.readline().strip())

            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    raise ValueError(
                        f"Expected 2 columns (rel_path, text), "
                        f"got {len(parts)} in line: {line}"
                    )

                rel_path = parts[0]
                text = parts[1]

                # Construct absolute path
                wav_path = str(root_path / rel_path)

                self.samples.append(JSUTSample(wav_path, text))

        print(
            f"[JSUT] Loaded {len(self.samples)} samples from {manifest_path}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Get a single sample.

        Parameters
        ----------
        idx : int
            Sample index

        Returns
        -------
        dict
            Dictionary containing waveform, labels, and metadata
        """
        item = self.samples[idx]
        wav, sr = torchaudio.load(item.wav_path)  # (C, T)

        # Mono
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)

        wav = wav.squeeze(0)  # (T,)
        label_ids = torch.tensor(
            text_to_ids(item.text, self.char2id), dtype=torch.long
        )

        return {
            "waveform": wav,
            "waveform_len": len(wav),
            "label_ids": label_ids,
            "label_len": len(label_ids),
            "text": item.text,
            "wav_path": item.wav_path,
        }


def jsut_collate_fn(batch: List[Dict[str, Any]]):
    """
    Collate function for batching JSUT samples.

    Parameters
    ----------
    batch : list
        List of sample dictionaries from __getitem__

    Returns
    -------
    dict
        Batched data with padded waveforms and concatenated labels
    """
    # Sort by length (optional but nice for packed sequences)
    batch = sorted(batch, key=lambda x: x["waveform_len"], reverse=True)

    waveforms = [b["waveform"] for b in batch]
    waveform_lens = torch.tensor(
        [b["waveform_len"] for b in batch], dtype=torch.long
    )

    labels = [b["label_ids"] for b in batch]
    label_lens = torch.tensor(
        [b["label_len"] for b in batch], dtype=torch.long
    )

    padded_wavs = pad_sequence(waveforms, batch_first=True)  # (B, T)
    concatenated_labels = torch.cat(labels, dim=0)  # (total_label_len,)

    texts = [b["text"] for b in batch]
    wav_paths = [b["wav_path"] for b in batch]

    return {
        "waveform": padded_wavs,
        "waveform_lens": waveform_lens,
        "labels": concatenated_labels,
        "label_lens": label_lens,
        "texts": texts,
        "wav_paths": wav_paths,
    }
