"""
ContentVec Dataset for audio and label loading, processing, and batching.
Adopted from ContentVec https://github.com/auspicious3000/contentvec,
licenced under the MIT licence found in the
https://github.com/auspicious3000/contentvec/blob/main/LICENSE.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
from scipy.signal import sosfilt
import itertools
import logging
import os
import sys
from typing import (
    Any,
    List,
    Optional,
    Union,
    Dict,
    Tuple,
)
from collections.abc import Iterable
import soundfile as sf

import numpy as np
import pickle

import torch
import torch.nn.functional as F
from .audio_utils import (
    params2sos,
    change_gender,
    change_gender_f0,
)


logger = logging.getLogger(__name__)


def load_audio(
        manifest_path: str,
        max_keep: int,
        min_keep: int
) -> Tuple[str, List[str], List[int], int, List[int]]:
    """
    Load audio file metadata from a manifest file, filtering entries by size.

    Parameters
    ----------
    manifest_path : str
        Path to the manifest file. The first line should be the root directory,
        followed by lines with tab-separated file names and their sizes.
    max_keep : int or None
        Maximum allowed size for an audio file. Files larger than this are skipped.
        If None, no upper limit is applied.
    min_keep : int or None
        Minimum allowed size for an audio file. Files smaller than this are skipped.
        If None, no lower limit is applied.

    Returns
    -------
    root : str
        The root directory for the audio files.
    names : list of str
        List of audio file names that passed the size constraints.
    inds : list of int
        List of line indices (starting from 1) for the kept files.
    tot : int
        Total number of entries (excluding the root line) in the manifest file.
    sizes : list of int
        List of sizes for the kept audio files.

    Notes
    -----
    Logs information about the number of loaded, skipped (short/long), and the size range of loaded files.

    Raises
    ------
    AssertionError
        If a line in the manifest file does not contain exactly two tab-separated items.
    """
    n_long, n_short = 0, 0
    names, inds, sizes = [], [], []
    with open(manifest_path) as f:
        root = f.readline().strip()
        for ind, line in enumerate(f):
            items = line.strip().split("\t")
            assert len(items) == 2, line
            sz = int(items[1])
            if min_keep is not None and sz < min_keep:
                n_short += 1
            elif max_keep is not None and sz > max_keep:
                n_long += 1
            else:
                names.append(items[0])
                inds.append(ind)
                sizes.append(sz)
    tot = ind + 1
    logger.info(
        (
            f"max_keep={max_keep}, min_keep={min_keep}, "
            f"loaded {len(names)}, skipped {n_short} short and {n_long} long, "
            f"longest-loaded={max(sizes)}, shortest-loaded={min(sizes)}"
        )
    )
    return root, names, inds, tot, sizes


def load_label(
        label_path: str,
        inds: List[int],
        tot: int
) -> List[str]:
    """
    Load and filter labels from a file based on provided indices.

    Parameters
    ----------
    label_path : str
        Path to the file containing labels, one per line.
    inds : list of int
        Indices specifying which labels to select from the file.
    tot : int
        Total number of labels expected in the file.

    Returns
    -------
    labels : list of str
        List of labels selected according to the provided indices.

    Raises
    ------
    AssertionError
        If the number of labels in the file does not match `tot`.
    """
    with open(label_path) as f:
        labels = [line.rstrip() for line in f]
        assert (
            len(labels) == tot
        ), f"number of labels does not match ({len(labels)} != {tot})"
        labels = [labels[i] for i in inds]
    return labels


def load_label_offset(
        label_path: str,
        inds: List[int],
        tot: int
) -> List[Tuple[int]]:
    """
    Load byte offsets for specific label indices from a label file.

    Given a path to a label file, a list of indices, and the total number of labels,
    this function computes the byte offsets for the specified indices. It ensures that
    the number of lines in the file matches the expected total and returns a list of
    (offset_start, offset_end) tuples for the requested indices.

    Parameters
    ----------
    label_path : str
        Path to the label file.
    inds : list of int
        Indices of the labels for which to compute offsets.
    tot : int
        Total number of labels expected in the file.

    Returns
    -------
    offsets : list of tuple of int
        List of (offset_start, offset_end) byte offsets for the specified indices.

    Raises
    ------
    AssertionError
        If the number of labels in the file does not match `tot`.
    """
    with open(label_path) as f:
        code_lengths = [len(line.encode("utf-8")) for line in f]
        assert (
            len(code_lengths) == tot
        ), f"number of labels does not match ({len(code_lengths)} != {tot})"
        offsets = list(itertools.accumulate([0] + code_lengths))
        offsets = [(offsets[i], offsets[i + 1]) for i in inds]
    return offsets


def verify_label_lengths(
    audio_sizes: List[int],
    audio_rate: float,
    label_path: str,
    label_rate: float,
    inds: List[int],
    tot: int,
    tol: Optional[float] = 0.1,  # tolerance in seconds
) -> None:
    """
    Verifies that the durations of audio samples and their corresponding label sequences match within a specified tolerance.

    Parameters
    ----------
    audio_sizes : list or array-like of int
        List of audio sample lengths (in samples).
    audio_rate : float
        Sampling rate of the audio (in Hz).
    label_path : str
        Path to the label file. Each line should correspond to a label sequence.
    label_rate : float
        Rate at which labels are sampled (in Hz). If negative, the function skips verification.
    inds : list or array-like of int
        Indices of the samples to verify.
    tot : int
        Total number of samples expected in the label file.
    tol : float, optional
        Tolerance for duration mismatch in seconds (default is 0.1).

    Notes
    -----
    If the absolute difference between the audio duration and label duration exceeds the specified tolerance,
    a warning is logged. If `label_rate` is negative, the function skips verification for sequence labels.
    Logs the total number of mismatched (audio, label) pairs if any are found.
    """
    if label_rate < 0:
        logger.info(f"{label_path} is sequence label. skipped")
        return

    with open(label_path) as f:
        lengths = [len(line.rstrip().split()) for line in f]
        assert len(lengths) == tot
        lengths = [lengths[i] for i in inds]
    num_invalid = 0
    for i, ind in enumerate(inds):
        dur_from_audio = audio_sizes[i] / audio_rate
        dur_from_label = lengths[i] / label_rate
        if abs(dur_from_audio - dur_from_label) > tol:
            logger.warning(
                (
                    f"audio and label duration differ too much "
                    f"(|{dur_from_audio} - {dur_from_label}| > {tol}) "
                    f"in line {ind+1} of {label_path}. Check if `label_rate` "
                    f"is correctly set (currently {label_rate}). "
                    f"num. of samples = {audio_sizes[i]}; "
                    f"label length = {lengths[i]}"
                )
            )
            num_invalid += 1
    if num_invalid > 0:
        logger.warning(
            f"total {num_invalid} (audio, label) pairs with mismatched lengths"
        )


Qmin, Qmax = 2, 5


class ContentvecDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for ContentVec training and validation.

    This dataset loads audio files and their corresponding labels, applies
    data augmentation (for training), and prepares batches for model input.
    Supports multiple label types, random cropping, audio padding, and
    speaker embedding integration.

    Parameters
    ----------
    manifest_path : str
        Path to the manifest file containing audio file information.
        The first line should be the root directory, followed by lines
        with tab-separated file names and their sizes.
    sample_rate : float
        Target sample rate for audio data in Hz.
    label_paths : List[str]
        List of paths to label files. Each file should contain one label
        sequence per line.
    label_rates : Union[List[float], float]
        List of label rates (in Hz) for each label file, or a single
        rate applied to all. Use -1 for sequence labels without frame
        alignment.
    pad_list : List[str]
        List of padding token indices for each label type.
    eos_list : List[str]
        List of end-of-sequence token indices for each label type.
    label_processors : Optional[List[Any]], optional
        List of label processor functions or objects for preprocessing
        labels. Default is None.
    max_keep_sample_size : Optional[int], optional
        Maximum sample size (in samples) to keep during loading. Samples
        exceeding this are filtered out. Default is None (no limit).
    min_keep_sample_size : Optional[int], optional
        Minimum sample size (in samples) to keep during loading. Samples
        below this are filtered out. Default is None (no limit).
    max_sample_size : Optional[int], optional
        Maximum sample size for cropping or padding during batching.
        Default is None (uses system maximum).
    pad_audio : bool, optional
        Whether to pad audio samples to max_sample_size. Default is False.
    normalize : bool, optional
        Whether to apply layer normalization to audio samples.
        Default is False.
    store_labels : bool, optional
        Whether to load all labels into memory. If False, labels are read
        from disk on demand. Default is True.
    random_crop : bool, optional
        Whether to randomly crop audio samples during batching.
        Default is False.
    crop : bool, optional
        Whether to crop audio samples to their declared size.
        Default is False.
    single_target : bool, optional
        Whether to use only the first label as target. If False, all
        labels are included. Default is False.
    spk2info : str, optional
        Path to a pickle file containing speaker information including
        embeddings and F0 ranges. Default is None.

    Attributes
    ----------
    split : str
        Dataset split name ('train' or 'valid').
    spk2info : Dict
        Dictionary mapping speaker IDs to their information.
    rng : np.random.Generator
        Random number generator for augmentation.
    audio_root : str
        Root directory for audio files.
    audio_names : List[str]
        List of relative audio file paths.
    sizes : List[int]
        List of audio sample sizes.
    num_labels : int
        Number of label types.

    Raises
    ------
    AssertionError
        If the split name is not 'train' or 'valid', or if the number
        of label processors does not match the number of label paths.
    """

    def __init__(
        self,
        manifest_path: str,
        sample_rate: float,
        label_paths: List[str],
        label_rates: Union[List[float], float],
        pad_list: List[str],
        eos_list: List[str],
        label_processors: Optional[List[Any]] = None,
        max_keep_sample_size: Optional[int] = None,
        min_keep_sample_size: Optional[int] = None,
        max_sample_size: Optional[int] = None,
        pad_audio: bool = False,
        normalize: bool = False,
        store_labels: bool = True,
        random_crop: bool = False,
        crop: bool = False,
        single_target: bool = False,
        spk2info=None,
    ):
        self.split = manifest_path.split('/')[-1][:-4]
        assert self.split in ['train', 'valid']
        with open(spk2info, "rb") as f:
            spk2info = pickle.load(f)
        self.spk2info = spk2info[self.split]
        self.rng = np.random.default_rng()
        self.Fc = np.exp(np.linspace(np.log(60), np.log(7600), 10))

        self.audio_root, self.audio_names, inds, tot, self.sizes = load_audio(
            manifest_path, max_keep_sample_size, min_keep_sample_size
        )
        self.sample_rate = sample_rate
        self.random_crop = random_crop
        self.crop = crop

        self.num_labels = len(label_paths)
        self.pad_list = pad_list
        self.eos_list = eos_list
        self.label_processors = label_processors
        self.single_target = single_target
        self.label_rates = (
            [label_rates for _ in range(len(label_paths))]
            if isinstance(label_rates, int)
            else label_rates
        )
        self.store_labels = store_labels
        if store_labels:
            self.label_list = [load_label(p, inds, tot) for p in label_paths]
        else:
            self.label_paths = label_paths
            self.label_offsets_list = [
                load_label_offset(p, inds, tot) for p in label_paths
            ]
        assert (
            label_processors is None
            or len(label_processors) == self.num_labels
        )
        for label_path, label_rate in zip(label_paths, self.label_rates):
            verify_label_lengths(
                self.sizes, sample_rate, label_path, label_rate, inds, tot
            )

        self.max_sample_size = (
            max_sample_size if max_sample_size is not None else sys.maxsize
        )
        self.pad_audio = pad_audio
        self.normalize = normalize
        logger.info(
            f"pad_audio={pad_audio}, random_crop={random_crop}, "
            f"crop={crop}, normalize={normalize}, "
            f"max_sample_size={self.max_sample_size}"
        )

    def random_eq(self, wav: np.ndarray, sr: int) -> np.ndarray:
        """
        Apply random equalization filter to audio waveform.

        Generates random EQ parameters and applies a 10-band parametric
        equalizer using second-order sections (SOS) filtering.

        Parameters
        ----------
        wav : np.ndarray
            Input audio waveform.
        sr : int
            Sampling rate of the audio waveform in Hz.

        Returns
        -------
        np.ndarray
            Equalized audio waveform with the same shape as input.

        Notes
        -----
        EQ parameters (gain and Q-factor) are randomly sampled for each
        call. Gain ranges from -12 to 12 dB, and Q-factor ranges from
        Qmin to Qmax.
        """
        z = self.rng.uniform(0, 1, size=(10,))
        Q = Qmin * (Qmax / Qmin)**z
        G = self.rng.uniform(-12, 12, size=(10,))
        sos = params2sos(G, self.Fc, Q, sr)
        return sosfilt(sos, wav)

    def random_formant_f0(
        self, wav: np.ndarray, sr: int, spk: str
    ) -> np.ndarray:
        """
        Apply random formant and F0 shifting to audio waveform.

        Uses speaker-specific F0 range to apply randomized voice
        transformation including formant shifting, pitch shifting, and
        pitch range modification.

        Parameters
        ----------
        wav : np.ndarray
            Input audio waveform.
        sr : int
            Sampling rate of the audio waveform in Hz.
        spk : str
            Speaker ID for retrieving F0 range information.

        Returns
        -------
        np.ndarray
            Transformed audio waveform.

        Notes
        -----
        Transformation ratios are randomly sampled with symmetric ranges
        (either increase or decrease by the same factor). Uses speaker's
        F0 range with fallback to default ranges based on voice type.
        """
        _, (lo, hi, _) = self.spk2info[spk]
        """Original ver."""
        # if lo==50:
        #    lo=75
        # if spk=="1447":
        #    lo, hi = 60, 400

        # ratio_fs = self.rng.uniform(1, 1.4)
        # coin = (self.rng.random() > 0.5)
        # ratio_fs = coin*ratio_fs + (1-coin)*(1/ratio_fs)

        # ratio_ps = self.rng.uniform(1, 2)
        # coin = (self.rng.random() > 0.5)
        # ratio_ps = coin*ratio_ps + (1-coin)*(1/ratio_ps)

        # ratio_pr = self.rng.uniform(1, 1.5)
        # coin = (self.rng.random() > 0.5)
        # ratio_pr = coin*ratio_pr + (1-coin)*(1/ratio_pr)

        """Modified ver. Range is a bit narrower."""
        # NOTE: lo, hi are arbitrary values, thus better values might be exist.
        if lo < 100:
            lo, hi = 75, 250
        if lo > 100:
            lo, hi = 100, 400
        ratio_fs = self.rng.uniform(1, 1.2)
        coin = (self.rng.random() > 0.5)
        ratio_fs = coin * ratio_fs + (1 - coin) * (1 / ratio_fs)

        ratio_ps = self.rng.uniform(1, 1.5)
        coin = (self.rng.random() > 0.5)
        ratio_ps = coin * ratio_ps + (1 - coin) * (1 / ratio_ps)

        ratio_pr = self.rng.uniform(1, 1.2)
        coin = (self.rng.random() > 0.5)
        ratio_pr = coin * ratio_pr + (1 - coin) * (1 / ratio_pr)

        return change_gender(wav, sr, lo, hi, ratio_fs, ratio_ps, ratio_pr)

    def fixed_formant_f0(
        self, wav: np.ndarray, sr: int, spk: str
    ) -> np.ndarray:
        """
        Apply fixed formant and F0 shifting to audio waveform.

        Uses speaker-specific F0 range to apply deterministic voice
        transformation for validation. The transformation parameters are
        fixed based on the speaker's voice type.

        Parameters
        ----------
        wav : np.ndarray
            Input audio waveform.
        sr : int
            Sampling rate of the audio waveform in Hz.
        spk : str
            Speaker ID for retrieving F0 range information.

        Returns
        -------
        np.ndarray
            Transformed audio waveform.

        Notes
        -----
        For low-pitched voices (lo < 100), applies upward formant shift.
        For high-pitched voices (lo > 100), applies downward formant
        shift. Ensures consistent validation across epochs.
        """
        _, (lo, hi, _) = self.spk2info[spk]
        """Original ver."""
        # if lo==50:
        #    lo=75
        #    ratio_fs, f0_med, ratio_pr = 1.2, 300, 1.2
        # else:
        #    ratio_fs, f0_med, ratio_pr = 0.8, 100, 0.8
        """Modified ver."""
        if lo < 100:
            lo, hi = 75, 250
            ratio_fs, f0_med, ratio_pr = 1.2, 300, 1.2
        if lo > 100:
            lo, hi = 100, 400
            ratio_fs, f0_med, ratio_pr = 0.8, 100, 0.8
        return change_gender_f0(wav, sr, lo, hi, ratio_fs, f0_med, ratio_pr)

    def get_audio(
        self, index: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and process audio file with augmentations.

        Loads audio file, applies augmentations (for training) or fixed
        transformations (for validation), and returns two versions along
        with speaker embedding.

        Parameters
        ----------
        index : int
            Index of the audio file in the dataset.

        Returns
        -------
        wav_1 : torch.Tensor
            First version of processed audio waveform.
        wav_2 : torch.Tensor
            Second version of processed audio waveform with different
            augmentation.
        spk_emb : torch.Tensor
            Speaker embedding vector.

        Notes
        -----
        For training, applies random formant/F0 shifting and random EQ
        twice independently. For validation, returns original audio and
        a fixed transformation. Both versions have the same length.

        Raises
        ------
        ValueError
            If dataset split is neither 'train' nor 'valid'.
        AssertionError
            If the two audio versions have different lengths.
        """
        fileName = self.audio_names[index]
        fileLen = self.sizes[index]
        # spk = fileName.split('/')[1]  # Original ver. Parent dir corresponds to speaker ID
        spk = fileName.split('/')[1].removesuffix('.flac')
        wav_path = os.path.join(self.audio_root, fileName)
        wav, cur_sample_rate = sf.read(wav_path)
        if wav.ndim == 2:
            wav = wav.mean(-1)
        assert wav.ndim == 1, wav.ndim
        if self.crop:
            wav = wav[:fileLen]

        if self.split == 'train':
            try:
                wav_1 = self.random_formant_f0(wav, cur_sample_rate, spk)
            except (UserWarning, RuntimeError):
                wav_1 = np.copy(wav)
                logger.debug(f"Praat error - {fileName}")
            wav_1 = self.random_eq(wav_1, cur_sample_rate)
            wav_1 = torch.from_numpy(wav_1).float()
            wav_1 = self.postprocess(wav_1, cur_sample_rate)

            try:
                wav_2 = self.random_formant_f0(wav, cur_sample_rate, spk)
            except (UserWarning, RuntimeError):
                wav_2 = np.copy(wav)
                logger.debug(f"Praat error - {fileName}")
            wav_2 = self.random_eq(wav_2, cur_sample_rate)
            wav_2 = torch.from_numpy(wav_2).float()
            wav_2 = self.postprocess(wav_2, cur_sample_rate)
        elif self.split == 'valid':
            wav_1 = torch.from_numpy(wav).float()
            wav_1 = self.postprocess(wav_1, cur_sample_rate)
            try:
                wav_2 = self.fixed_formant_f0(wav, cur_sample_rate, spk)
            except (UserWarning, RuntimeError):
                wav_2 = np.copy(wav)
                logger.debug(f"Praat error - {fileName}")
            wav_2 = torch.from_numpy(wav_2).float()
            wav_2 = self.postprocess(wav_2, cur_sample_rate)
        else:
            raise ValueError('Invalid dataset mode!')
        assert len(wav_1) == len(wav_2), "Different audio lengths!"
        spk_emb, _ = self.spk2info[spk]
        spk_emb = torch.from_numpy(spk_emb).float()
        return wav_1, wav_2, spk_emb

    def get_label(self, index: int, label_idx: int) -> str:
        """
        Retrieve a single label for a sample.

        Loads label from memory or disk and optionally applies
        preprocessing.

        Parameters
        ----------
        index : int
            Sample index.
        label_idx : int
            Index of the label type to retrieve.

        Returns
        -------
        str
            Processed label string.

        Notes
        -----
        If store_labels is True, retrieves from pre-loaded memory.
        Otherwise, reads from disk using byte offsets for efficiency.
        """
        if self.store_labels:
            label = self.label_list[label_idx][index]
        else:
            with open(self.label_paths[label_idx]) as f:
                offset_s, offset_e = self.label_offsets_list[label_idx][index]
                f.seek(offset_s)
                label = f.read(offset_e - offset_s)

        if self.label_processors is not None:
            label = self.label_processors[label_idx](label)
        return label

    def get_labels(self, index: int) -> List[str]:
        """
        Retrieve all labels for a sample.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        List[str]
            List of labels, one for each label type.
        """
        return [self.get_label(index, i) for i in range(self.num_labels)]

    def __getitem__(
        self, index: int
    ) -> Dict[str, Union[int, torch.Tensor, List[str]]]:
        """
        Get a single sample from the dataset.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        Dict[str, Union[int, torch.Tensor, List[str]]]
            Dictionary containing:
            - 'id': Sample index
            - 'source_1': First audio version
            - 'source_2': Second audio version
            - 'label_list': List of labels
            - 'spk_emb': Speaker embedding
        """
        wav_1, wav_2, spk_emb = self.get_audio(index)
        labels = self.get_labels(index)

        return {
            "id": index,
            "source_1": wav_1,
            "source_2": wav_2,
            "label_list": labels,
            "spk_emb": spk_emb
        }

    def __len__(self) -> int:
        """
        Return the total number of samples in the dataset.

        Returns
        -------
        int
            Number of samples.
        """
        return len(self.sizes)

    def crop_to_max_size(
        self, wav_1: torch.Tensor, wav_2: torch.Tensor, target_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Crop two audio waveforms to a target size.

        Parameters
        ----------
        wav_1 : torch.Tensor
            First audio waveform.
        wav_2 : torch.Tensor
            Second audio waveform.
        target_size : int
            Target number of samples.

        Returns
        -------
        wav_1_cropped : torch.Tensor
            Cropped first waveform.
        wav_2_cropped : torch.Tensor
            Cropped second waveform.
        start : int
            Starting index of the crop (0 if no cropping needed).

        Notes
        -----
        If random_crop is True, selects a random crop position.
        Otherwise, crops from the beginning.
        """
        size = len(wav_1)
        diff = size - target_size
        if diff <= 0:
            return wav_1, wav_2, 0

        start, end = 0, target_size
        if self.random_crop:
            start = np.random.randint(0, diff + 1)
            end = size - diff + start
        return wav_1[start:end], wav_2[start:end], start

    def collater(
        self,
        samples: List[Dict[str, Union[int, torch.Tensor, List[str]]]]
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """
        Collate a list of samples into a batch for model input.

        Processes samples by filtering invalid ones, padding or trimming
        audio to consistent length, stacking speaker embeddings, and
        preparing label targets.

        Parameters
        ----------
        samples : List[Dict[str, Union[int, torch.Tensor, List[str]]]]
            List of sample dictionaries from __getitem__.

        Returns
        -------
        Dict[str, Union[torch.Tensor, List[torch.Tensor]]]
            Batch dictionary containing:
            - 'id': Tensor of sample IDs
            - 'net_input': Dictionary with 'source_1', 'source_2',
              'padding_mask_1', and 'spk_emb'
            - 'target' or 'target_list': Target labels
            - 'target_lengths' or 'target_lengths_list': Label lengths
            - 'ntokens' or 'ntokens_list': Total number of tokens
            Returns empty dict if no valid samples.

        Notes
        -----
        Audio arrays are padded or trimmed based on pad_audio and
        max_sample_size settings. Handles both single and multiple
        target label scenarios.
        """
        samples = [s for s in samples if s["source_1"] is not None]
        if len(samples) == 0:
            return {}

        audios_1 = [s["source_1"] for s in samples]
        audios_2 = [s["source_2"] for s in samples]
        audio_sizes = [len(s) for s in audios_1]
        if self.pad_audio:
            audio_size = min(max(audio_sizes), self.max_sample_size)
        else:
            audio_size = min(min(audio_sizes), self.max_sample_size)
        (
            collated_audios_1,
            collated_audios_2,
            padding_mask,
            audio_starts
        ) = self._collater_audio(audios_1, audios_2, audio_size)

        spk_embs = [s["spk_emb"] for s in samples]
        collated_embs = self._collater_speaker(spk_embs)

        targets_by_label = [
            [s["label_list"][i] for s in samples]
            for i in range(self.num_labels)
        ]
        targets_list, lengths_list, ntokens_list = self._collater_label(
            targets_by_label, audio_size, audio_starts
        )

        net_input = {
            "source_1": collated_audios_1,
            "source_2": collated_audios_2,
            "padding_mask_1": padding_mask,
            "spk_emb": collated_embs
        }
        batch = {
            "id": torch.LongTensor([s["id"] for s in samples]),
            "net_input": net_input,
        }

        if self.single_target:
            batch["target_lengths"] = lengths_list[0]
            batch["ntokens"] = ntokens_list[0]
            batch["target"] = targets_list[0]
        else:
            batch["target_lengths_list"] = lengths_list
            batch["ntokens_list"] = ntokens_list
            batch["target_list"] = targets_list
        return batch

    def _collater_speaker(
        self, spk_embs: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Stack speaker embeddings into a batch tensor.

        Parameters
        ----------
        spk_embs : List[torch.Tensor]
            List of speaker embedding tensors.

        Returns
        -------
        torch.Tensor
            Stacked speaker embeddings with shape (batch_size, emb_dim).
        """
        collated_speakers = torch.stack(spk_embs)
        return collated_speakers

    def _collater_audio(
        self,
        audios_1: List[torch.Tensor],
        audios_2: List[torch.Tensor],
        audio_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.BoolTensor, List[int]]:
        """
        Collate audio waveforms into padded tensors.

        Parameters
        ----------
        audios_1 : List[torch.Tensor]
            List of first audio version tensors.
        audios_2 : List[torch.Tensor]
            List of second audio version tensors.
        audio_size : int
            Target size for all audio samples.

        Returns
        -------
        collated_audios_1 : torch.Tensor
            Batched first audio versions, shape (batch_size, audio_size).
        collated_audios_2 : torch.Tensor
            Batched second audio versions, shape (batch_size, audio_size).
        padding_mask : torch.BoolTensor
            Boolean mask indicating padded positions (True for padding).
        audio_starts : List[int]
            List of crop starting positions for each sample.

        Notes
        -----
        Shorter samples are zero-padded. Longer samples are cropped
        using crop_to_max_size method.
        """
        collated_audios_1 = audios_1[0].new_zeros(len(audios_1), audio_size)
        collated_audios_2 = audios_2[0].new_zeros(len(audios_2), audio_size)
        padding_mask = (
            torch.BoolTensor(collated_audios_1.shape).fill_(False)
        )
        audio_starts = [0 for _ in audios_1]
        for i, (audio_1, audio_2) in enumerate(zip(audios_1, audios_2)):
            diff = len(audio_1) - audio_size
            if diff == 0:
                collated_audios_1[i] = audio_1
                collated_audios_2[i] = audio_2
            elif diff < 0:
                assert self.pad_audio
                collated_audios_1[i] = torch.cat(
                    [audio_1, audio_1.new_full((-diff,), 0.0)]
                )
                collated_audios_2[i] = torch.cat(
                    [audio_2, audio_2.new_full((-diff,), 0.0)]
                )
                padding_mask[i, diff:] = True
            else:
                collated_audios_1[i], collated_audios_2[i], audio_starts[i] = self.crop_to_max_size(
                    audio_1, audio_2, audio_size
                )
        return collated_audios_1, collated_audios_2, padding_mask, audio_starts

    def _collater_frm_label(
        self,
        targets: List[torch.Tensor],
        audio_size: int,
        audio_starts: List[int],
        label_rate: float,
        pad: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Collate frame-aligned labels into a padded tensor.

        Converts audio-space crop positions to label-space positions
        and crops labels accordingly.

        Parameters
        ----------
        targets : List[torch.Tensor]
            List of label tensors.
        audio_size : int
            Size of audio samples after cropping/padding.
        audio_starts : List[int]
            Starting positions of audio crops.
        label_rate : float
            Label sampling rate in Hz (must be positive).
        pad : int
            Padding token index.

        Returns
        -------
        targets : torch.Tensor
            Padded label tensor, shape (batch_size, max_label_len).
        lengths : torch.Tensor
            Label lengths for each sample.
        ntokens : int
            Total number of label tokens in the batch.

        Notes
        -----
        Uses label_rate to convert audio positions to label frame
        positions. Ensures all labels have consistent length within
        the batch.
        """
        assert label_rate > 0
        s2f = label_rate / self.sample_rate
        frm_starts = [int(round(s * s2f)) for s in audio_starts]
        frm_size = int(round(audio_size * s2f))
        if not self.pad_audio:
            rem_size = [len(t) - s for t, s in zip(targets, frm_starts)]
            frm_size = min(frm_size, *rem_size)
        targets = [t[s: s + frm_size] for t, s in zip(targets, frm_starts)]
        logger.debug(f"audio_starts={audio_starts}")
        logger.debug(f"frame_starts={frm_starts}")
        logger.debug(f"frame_size={frm_size}")

        lengths = torch.LongTensor([len(t) for t in targets])
        ntokens = lengths.sum().item()
        targets = self._collate_tokens(targets, pad_idx=pad, left_pad=False)
        return targets, lengths, ntokens

    def _collater_seq_label(
        self, targets: List[torch.Tensor], pad: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Collate sequence labels into a padded tensor.

        Parameters
        ----------
        targets : List[torch.Tensor]
            List of label sequence tensors.
        pad : int
            Padding token index.

        Returns
        -------
        targets : torch.Tensor
            Padded label tensor, shape (batch_size, max_seq_len).
        lengths : torch.Tensor
            Sequence lengths for each sample.
        ntokens : int
            Total number of tokens in the batch.

        Notes
        -----
        Used for labels without frame alignment (label_rate == -1).
        """
        lengths = torch.LongTensor([len(t) for t in targets])
        ntokens = lengths.sum().item()
        targets = self._collate_tokens(targets, pad_idx=pad, left_pad=False)
        return targets, lengths, ntokens

    def _collater_label(
        self,
        targets_by_label: List[List[torch.Tensor]],
        audio_size: int,
        audio_starts: List[int]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[int]]:
        """
        Collate all label types for a batch.

        Parameters
        ----------
        targets_by_label : List[List[torch.Tensor]]
            Nested list where outer list corresponds to label types and
            inner list to samples.
        audio_size : int
            Size of audio samples after cropping/padding.
        audio_starts : List[int]
            Starting positions of audio crops.

        Returns
        -------
        targets_list : List[torch.Tensor]
            List of collated label tensors, one per label type.
        lengths_list : List[torch.Tensor]
            List of length tensors, one per label type.
        ntokens_list : List[int]
            List of total token counts, one per label type.

        Notes
        -----
        Handles both frame-aligned labels (label_rate > 0) and sequence
        labels (label_rate == -1) appropriately.
        """
        targets_list, lengths_list, ntokens_list = [], [], []
        itr = zip(targets_by_label, self.label_rates, self.pad_list)
        for targets, label_rate, pad in itr:
            if label_rate == -1:
                targets, lengths, ntokens = self._collater_seq_label(
                    targets, pad
                )
            else:
                targets, lengths, ntokens = self._collater_frm_label(
                    targets, audio_size, audio_starts, label_rate, pad
                )
            targets_list.append(targets)
            lengths_list.append(lengths)
            ntokens_list.append(ntokens)
        return targets_list, lengths_list, ntokens_list

    @staticmethod
    def _collate_tokens(
        values: List[torch.Tensor],
        pad_idx: int,
        eos_idx: int = None,
        left_pad: bool = False,
        move_eos_to_beginning: bool = False,
        pad_to_length: int = None,
        pad_to_multiple: int = 1,
        pad_to_bsz: int = None,
    ) -> torch.Tensor:
        """
        Convert a list of 1D tensors into a padded 2D tensor.

        Parameters
        ----------
        values : List[torch.Tensor]
            List of 1D tensors to collate.
        pad_idx : int
            Index to use for padding.
        eos_idx : int, optional
            End-of-sequence token index. Default is None.
        left_pad : bool, optional
            Whether to pad on the left side. Default is False.
        move_eos_to_beginning : bool, optional
            Whether to move EOS token to the beginning. Default is False.
        pad_to_length : int, optional
            Minimum length to pad to. Default is None.
        pad_to_multiple : int, optional
            Ensure padded length is a multiple of this value.
            Default is 1.
        pad_to_bsz : int, optional
            Minimum batch size to pad to. Default is None.

        Returns
        -------
        torch.Tensor
            Padded 2D tensor of shape (batch_size, max_length).

        Notes
        -----
        Supports various padding configurations for different use cases.
        If move_eos_to_beginning is True, the EOS token (or last token)
        is moved to the first position.
        """
        size = max(v.size(0) for v in values)
        size = size if pad_to_length is None else max(size, pad_to_length)
        if pad_to_multiple != 1 and size % pad_to_multiple != 0:
            size = int(((size - 0.1) // pad_to_multiple + 1) * pad_to_multiple)

        batch_size = (
            len(values) if pad_to_bsz is None
            else max(len(values), pad_to_bsz)
        )
        res = values[0].new(batch_size, size).fill_(pad_idx)

        def copy_tensor(src, dst):
            assert dst.numel() == src.numel()
            if move_eos_to_beginning:
                if eos_idx is None:
                    dst[0] = src[-1]
                else:
                    dst[0] = eos_idx
                dst[1:] = src[:-1]
            else:
                dst.copy_(src)

        for i, v in enumerate(values):
            copy_tensor(
                v,
                res[i][size - len(v):] if left_pad else res[i][: len(v)]
            )
        return res

    def num_tokens(self, index: int) -> int:
        """
        Return the number of tokens for a sample.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        int
            Number of tokens (same as sample size).
        """
        return self.size(index)

    def size(self, index: int) -> int:
        """
        Return the size of a sample.

        Parameters
        ----------
        index : int
            Sample index.

        Returns
        -------
        int
            Sample size in number of audio samples, capped at
            max_sample_size if pad_audio is False.
        """
        if self.pad_audio:
            return self.sizes[index]
        return min(self.sizes[index], self.max_sample_size)

    def ordered_indices(self, shuffle: bool = True) -> np.ndarray:
        """
        Return ordered indices for batching.

        Parameters
        ----------
        shuffle : bool, optional
            Whether to shuffle indices. Default is True.

        Returns
        -------
        np.ndarray
            Array of indices ordered by size (descending) and optionally
            shuffled.

        Notes
        -----
        Uses lexicographic sorting with shuffle as primary key and size
        as secondary key. This ensures similar-length samples are
        grouped together for efficient batching.
        """
        if shuffle:
            order = [np.random.permutation(len(self))]
        else:
            order = [np.arange(len(self))]

        order.append(self.sizes)
        return np.lexsort(order)[::-1]

    def postprocess(
        self, wav: torch.Tensor, cur_sample_rate: int
    ) -> torch.Tensor:
        """
        Apply postprocessing to audio waveform.

        Parameters
        ----------
        wav : torch.Tensor
            Input audio waveform.
        cur_sample_rate : int
            Current sample rate of the audio.

        Returns
        -------
        torch.Tensor
            Postprocessed audio waveform.

        Raises
        ------
        Exception
            If current sample rate does not match target sample rate.

        Notes
        -----
        Applies layer normalization if self.normalize is True.
        """
        if cur_sample_rate != self.sample_rate:
            raise Exception(f"sr {cur_sample_rate} != {self.sample_rate}")
        if self.normalize:
            with torch.no_grad():
                wav = F.layer_norm(wav, wav.shape)
        return wav

    def filter_indices_by_size(
        self,
        indices: np.ndarray,
        max_sizes,
        ignore_invalid_inputs: bool = False
    ) -> np.ndarray:
        """
        Filter sample indices by size constraints.

        Removes indices for samples that exceed the specified maximum
        size limits.

        Parameters
        ----------
        indices : np.ndarray
            Original array of sample indices.
        max_sizes : int, float, list, tuple, or dict
            Maximum sample size constraint(s). Can be a single value
            or separate limits for different dimensions.
        ignore_invalid_inputs : bool, optional
            Whether to ignore (skip) invalid inputs instead of raising
            an exception. Default is False.

        Returns
        -------
        np.ndarray
            Filtered array of valid sample indices.

        Raises
        ------
        Exception
            If invalid samples are found and ignore_invalid_inputs is
            False.

        Notes
        -----
        Logs warnings about skipped samples when invalid inputs are
        ignored. Supports various size specification formats for
        flexibility.
        """
        if isinstance(max_sizes, float) or isinstance(max_sizes, int):
            if hasattr(self, "sizes") and isinstance(self.sizes, np.ndarray):
                ignored = indices[self.sizes[indices] > max_sizes].tolist()
                indices = indices[self.sizes[indices] <= max_sizes]
            elif (
                hasattr(self, "sizes")
                and isinstance(self.sizes, list)
                and len(self.sizes) == 1
            ):
                ignored = indices[self.sizes[0][indices] > max_sizes].tolist()
                indices = indices[self.sizes[0][indices] <= max_sizes]
            else:
                indices, ignored = self._filter_by_size_dynamic(
                    indices, self.size, max_sizes
                )
        else:
            indices, ignored = self._filter_by_size_dynamic(
                indices, self.size, max_sizes
            )
        if len(ignored) > 0:
            if not ignore_invalid_inputs:
                raise Exception(
                    (
                        "Size of sample #{} is invalid (={}) since max_positions={}, "
                        "skip this example with --skip-invalid-size-inputs-valid-test"
                    ).format(ignored[0], self.size(ignored[0]), max_sizes)
                )
            logger.warning(
                (
                    "{:,} samples have invalid sizes and will be skipped, "
                    "max_positions={}, first few sample ids={}"
                ).format(len(ignored), max_sizes, ignored[:10])
            )
        return indices

    @staticmethod
    def _filter_by_size_dynamic(
        indices, size_fn, max_positions, raise_exception=False
    ):
        """
        Dynamically filter indices based on size function.

        Parameters
        ----------
        indices : iterable
            Indices to filter.
        size_fn : callable
            Function that returns size for a given index.
        max_positions : int, float, list, tuple, or dict
            Maximum position/size constraints.
        raise_exception : bool, optional
            Whether to raise exception on filtered items.
            Default is False.

        Returns
        -------
        indices : np.ndarray
            Filtered indices.
        ignored : list
            List of ignored indices.

        Notes
        -----
        Helper method that supports complex size constraint checking
        including dictionary-based constraints for multiple dimensions.
        """
        def compare_leq(a, b):
            return a <= b if not isinstance(a, tuple) else max(a) <= b

        def collect_filtered(function, iterable, filtered):
            """
            Filter iterable and collect filtered elements.

            Similar to filter() but collects filtered elements in a list.

            Parameters
            ----------
            function : callable
                Function returning False for elements to filter.
            iterable : iterable
                Iterable to filter.
            filtered : list
                List to store filtered elements.

            Yields
            ------
            el
                Elements that pass the filter function.
            """
            for el in iterable:
                if function(el):
                    yield el
                else:
                    filtered.append(el)

        def check_size(idx):
            if isinstance(max_positions, float) or isinstance(
                max_positions, int
            ):
                return size_fn(idx) <= max_positions
            elif isinstance(max_positions, dict):
                idx_size = size_fn(idx)
                assert isinstance(idx_size, dict)
                intersect_keys = (
                    set(max_positions.keys()) & set(idx_size.keys())
                )
                return all(
                    all(
                        a is None or b is None or a <= b
                        for a, b in zip(idx_size[key], max_positions[key])
                    )
                    for key in intersect_keys
                )
            else:
                if not isinstance(size_fn(idx), Iterable):
                    return all(size_fn(idx) <= b for b in max_positions)
                return all(
                    a is None or b is None or a <= b
                    for a, b in zip(size_fn(idx), max_positions)
                )

        ignored = []
        itr = collect_filtered(check_size, indices, ignored)
        indices = np.fromiter(itr, dtype=np.int64, count=-1)
        return indices, ignored
