"""
Custom PyTorch Samplers for batching sequences by size, with support for
distributed training and stateful checkpointing.

Part of code adapted from Fairseq https://github.com/facebookresearch/fairseq,
licenced under the MIT licence found in the
https://github.com/facebookresearch/fairseq/blob/main/LICENSE
Copyright (c) Facebook, Inc. and its affiliates.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
from torch.utils.data import (
    Sampler,
    DistributedSampler
)
from typing import (
    List,
    Optional,
    Dict,
    Callable,
    Iterator,
)
import numpy as np
import torch
import torch.distributed as dist
import contextlib


@contextlib.contextmanager
def numpy_seed(seed: int, *addl_seeds: int):
    """
    Context manager which seeds the NumPy PRNG with the specified seed and
    restores the state afterward.

    Parameters
    ----------
    seed : int or None
        Random seed for NumPy PRNG. If None, no seeding is performed.
    *addl_seeds : int
        Additional seeds to combine with the main seed via hashing.

    Yields
    ------
    None
        Context within which NumPy random state is seeded.

    Notes
    -----
    The original random state is restored upon exiting the context.
    Multiple seeds are combined using hash function modulo 1e6.
    """
    if seed is None:
        yield
        return
    if len(addl_seeds) > 0:
        seed = int(hash((seed, *addl_seeds)) % 1e6)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def batch_by_size_vec(
    indices: np.ndarray,
    num_tokens_vec: np.ndarray,
    max_tokens: int,
    max_sentences: int,
    bsz_mult: int,
) -> List[np.ndarray]:
    """
    Batch indices by size using precomputed token counts.

    Parameters
    ----------
    indices : np.ndarray
        Array of dataset indices to batch.
    num_tokens_vec : np.ndarray
        Array of token counts for each index.
    max_tokens : int
        Maximum number of tokens per batch. Non-positive values disable
        this constraint.
    max_sentences : int
        Maximum number of sentences per batch. Non-positive values disable
        this constraint.
    bsz_mult : int
        Require batch size to be less than N or a multiple of N.

    Returns
    -------
    List[np.ndarray]
        List of batches, where each batch is an array of indices.

    Notes
    -----
    This function efficiently batches sequences while respecting both
    max_tokens and max_sentences constraints. It uses vectorized operations
    for performance and handles edge cases like overflow and batch size
    requirements.
    """
    if indices.shape[0] == 0:
        return []

    assert max_tokens <= 0 or np.max(num_tokens_vec) <= max_tokens, (
        f"Sentences lengths should not exceed max_tokens={max_tokens}"
    )

    indices_len = indices.shape[0]
    batches_ends = np.zeros(indices_len, dtype=np.int32)

    pos = 0
    new_batch_end = 0

    new_batch_max_tokens = 0
    new_batch_sentences = 0
    new_batch_num_tokens = 0

    overflow = False
    size_matches_with_bsz_mult = False

    batches_count = 0
    batch_start = 0
    tail_max_tokens = 0
    batch_max_tokens = 0

    for pos in range(indices_len):
        # At every pos we keep stats about the last complete batch
        # [batch_start:batch_end), and tail [batch_end:pos].
        # 1) Every time when (batch + tail) forms a valid batch
        #    (according to max_tokens, max_sentences and bsz_mult) we
        #    append tail to batch.
        # 2) When (batch+tail) violates max_tokens or max_sentences
        #    constraints we finalize running batch, and tail becomes
        #    a new batch.
        # 3) There is a corner case when tail also violates constraints.
        #    In that situation [batch_end:pos-1] (tail without the
        #    current pos) gets added to the finalized batches, while
        #    [pos:pos] becomes a new tail.
        #
        # Important: For the sake of performance try to avoid using
        # function calls within this loop.

        tail_max_tokens = tail_max_tokens \
            if tail_max_tokens > num_tokens_vec[pos] \
            else num_tokens_vec[pos]
        new_batch_end = pos + 1
        new_batch_max_tokens = batch_max_tokens \
            if batch_max_tokens > tail_max_tokens \
            else tail_max_tokens
        new_batch_sentences = new_batch_end - batch_start
        new_batch_num_tokens = (
            new_batch_sentences * new_batch_max_tokens
        )

        overflow = (new_batch_sentences > max_sentences > 0 or
                    new_batch_num_tokens > max_tokens > 0)
        size_matches_with_bsz_mult = (
            new_batch_sentences < bsz_mult or
            new_batch_sentences % bsz_mult == 0
        )

        if overflow:
            tail_num_tokens = tail_max_tokens * \
                (new_batch_end - batches_ends[batches_count])
            tail_overflow = tail_num_tokens > max_tokens > 0
            # In case of a tail overflow finalize two batches
            if tail_overflow:
                batches_count += 1
                batches_ends[batches_count] = pos
                tail_max_tokens = num_tokens_vec[pos]
            batch_start = batches_ends[batches_count]
            batches_count += 1
            new_batch_max_tokens = tail_max_tokens

        if overflow or size_matches_with_bsz_mult:
            batches_ends[batches_count] = new_batch_end
            batch_max_tokens = new_batch_max_tokens
            tail_max_tokens = 0
    if batches_ends[batches_count] != indices_len:
        batches_count += 1
    # Memory and time-efficient split
    return np.split(indices, batches_ends[:batches_count])


def batch_by_size_fn(
    indices: np.ndarray,
    num_tokens_fn: Callable[[int], int],
    max_tokens: int,
    max_sentences: int,
    bsz_mult: int,
) -> List[np.ndarray]:
    """
    Batch indices by size using a callable to compute token counts.

    Parameters
    ----------
    indices : np.ndarray
        Array of dataset indices to batch.
    num_tokens_fn : Callable[[int], int]
        Function that returns the number of tokens for a given index.
    max_tokens : int
        Maximum number of tokens per batch. Non-positive values disable
        this constraint.
    max_sentences : int
        Maximum number of sentences per batch. Non-positive values disable
        this constraint.
    bsz_mult : int
        Require batch size to be less than N or a multiple of N.

    Returns
    -------
    List[np.ndarray]
        List of batches, where each batch is an array of indices.

    Notes
    -----
    This function wraps batch_by_size_vec by first computing token counts
    for all indices using the provided callable.
    """
    indices_len = indices.shape[0]
    num_tokens_vec = np.zeros(indices_len, dtype=np.int64)

    for pos in range(indices_len):
        num_tokens_vec[pos] = num_tokens_fn(indices[pos])
    return batch_by_size_vec(
        indices, num_tokens_vec, max_tokens,
        max_sentences, bsz_mult
    )


class BatchBySizeSampler(Sampler):
    """
    A PyTorch Sampler that yields mini-batches of indices bucketed by size.

    This sampler creates batches that respect both token count and sentence
    count constraints, making it suitable for variable-length sequence data.
    Supports stateful checkpointing for resumable training.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        The dataset to sample from. Must implement ordered_indices() and
        filter_indices_by_size() methods.
    num_tokens_fn : Callable[[int], int]
        Function that returns the number of tokens for a given index.
    max_tokens : int, optional
        Maximum number of tokens in each batch. Default is None (no limit).
    max_sentences : int, optional
        Maximum number of sentences in each batch. Default is None
        (no limit).
    required_batch_size_multiple : int, optional
        Require batch size to be less than N or a multiple of N.
        Default is 1.
    shuffle : bool, optional
        Whether to shuffle indices before batching. Default is True.
    seed : int, optional
        Random seed for shuffling. Default is 1337.
    ignore_invalid_inputs : bool, optional
        Whether to ignore inputs that exceed max_tokens. Default is False.

    Attributes
    ----------
    _batch_counter : int
        Tracks current iteration position for stateful checkpointing.
    """

    def __init__(
        self,
        dataset,
        num_tokens_fn: Callable[[int], int],
        max_tokens: Optional[int] = None,
        max_sentences: Optional[int] = None,
        required_batch_size_multiple: int = 1,
        shuffle: bool = True,
        seed: int = 1337,
        ignore_invalid_inputs: bool = False,
    ):
        super().__init__()
        self.dataset = dataset
        self.num_tokens_fn = num_tokens_fn
        self.max_tokens = max_tokens if max_tokens is not None else -1
        self.max_sentences = (
            max_sentences if max_sentences is not None else -1
        )
        self.required_batch_size_multiple = required_batch_size_multiple
        self.shuffle = shuffle
        self.seed = seed
        self.ignore_invalid_inputs = ignore_invalid_inputs
        self._batch_counter = 0  # Track iteration position

    def __iter__(self) -> Iterator[List[int]]:
        """
        Generate batches of indices.

        Yields
        ------
        List[int]
            A batch of dataset indices.

        Notes
        -----
        The iteration can be resumed from a checkpoint by restoring the
        _batch_counter attribute via load_state_dict().
        """
        with numpy_seed(self.seed):
            indices = self.dataset.ordered_indices(self.shuffle)
        if self.max_tokens is not None:
            indices = self.dataset.filter_indices_by_size(
                indices, self.max_tokens, self.ignore_invalid_inputs
            )

        # Generate batches using the existing batch_by_size_fn
        batches = batch_by_size_fn(
            indices,
            self.num_tokens_fn,
            self.max_tokens,
            self.max_sentences,
            self.required_batch_size_multiple,
        )

        # Resume from saved position
        start_idx = self._batch_counter
        for i, batch in enumerate(batches):
            if i >= start_idx:
                self._batch_counter = i + 1
                yield batch.tolist()

        # Reset counter after full iteration
        self._batch_counter = 0

    def __len__(self) -> int:
        """
        Return the exact number of batches.

        Returns
        -------
        int
            Total number of batches that will be generated.

        Notes
        -----
        This method generates all batches to compute the exact count,
        which may be computationally expensive for large datasets.
        """
        with numpy_seed(self.seed):
            # Get ordered indices
            indices = self.dataset.ordered_indices(self.shuffle)

            # Filter indices by size if max_tokens is set
            if self.max_tokens is not None:
                indices = self.dataset.filter_indices_by_size(
                    indices, self.max_tokens, self.ignore_invalid_inputs
                )

            # Generate batches using batch_by_size_fn
            batches = batch_by_size_fn(
                indices,
                self.num_tokens_fn,
                self.max_tokens,
                self.max_sentences,
                self.required_batch_size_multiple,
            )

            # Return the exact number of batches
        return len(batches)

    def state_dict(self) -> Dict:
        """
        Return the state of the sampler for checkpointing.

        Returns
        -------
        Dict
            Dictionary containing sampler state with keys:
            - 'seed': Random seed
            - 'batch_counter': Current batch position
        """
        return {
            'seed': self.seed,
            'batch_counter': self._batch_counter,
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        """
        Load the state of the sampler from a checkpoint.

        Parameters
        ----------
        state_dict : Dict
            Dictionary containing sampler state.

        Notes
        -----
        This method restores the sampler to its checkpointed state,
        allowing training to resume from the exact batch position.
        """
        self.seed = state_dict.get('seed', self.seed)
        self._batch_counter = state_dict.get('batch_counter', 0)


class DistributedBatchBySizeSampler(DistributedSampler):
    """
    A distributed wrapper for BatchBySizeSampler that distributes batches
    across multiple processes.

    This sampler ensures each process receives a subset of batches for
    distributed training, with support for epoch-based shuffling and
    stateful checkpointing.

    Parameters
    ----------
    batch_sampler : BatchBySizeSampler
        The initialized batch-by-size sampler to wrap and distribute.
    num_replicas : int, optional
        Number of processes participating in distributed training. If None,
        the world size is retrieved from the current distributed group.
    rank : int, optional
        Rank of the current process within num_replicas. If None,
        the rank is retrieved from the current distributed group.
    shuffle : bool, optional
        If True, the list of batch indices will be shuffled. Default is
        True.
    seed : int, optional
        Random seed used to shuffle the batch_sampler if shuffle is True.
        This number should be identical across all processes. Default is 0.
    drop_last : bool, optional
        If True, drops the tail of the data to make it evenly divisible
        across the number of replicas. If False, pads with repeated
        batches. Default is False.

    Attributes
    ----------
    epoch : int
        Current epoch number, used for deterministic shuffling.
    num_samples : int
        Number of batches assigned to this process.
    total_size : int
        Total number of batches across all processes.
    subset : List[List[int]]
        Batches assigned to this process.
    """

    def __init__(
        self,
        batch_sampler: BatchBySizeSampler,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.batch_sampler = batch_sampler

        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError(
                    "Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError(
                    "Requires distributed package to be available")
            rank = dist.get_rank()

        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.epoch = 0
        self.seed = seed
        self.drop_last = drop_last

        # Initialize the distributed batches
        self._update_distributed_batches()

    def _update_distributed_batches(self) -> None:
        """
        Update distributed batches based on current epoch.

        Notes
        -----
        This method redistributes batches across processes based on the
        current epoch and shuffle settings. It ensures deterministic
        shuffling by combining the seed with the epoch number.
        """
        # Generate all batches from the underlying sampler
        all_batches = list(self.batch_sampler)

        if self.shuffle:
            # Create a generator with epoch-dependent seed for consistent
            # shuffling
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            # Shuffle batch indices
            perm = torch.randperm(len(all_batches), generator=g).tolist()
            all_batches = [all_batches[i] for i in perm]

        # Distribute batches across replicas
        if self.drop_last:
            # Drop batches to make evenly divisible
            self.total_size = (
                len(all_batches) - len(all_batches) % self.num_replicas
            )
            all_batches = all_batches[:self.total_size]
        else:
            # Pad with repeated batches to make evenly divisible
            padding_size = (
                self.num_replicas - len(all_batches) % self.num_replicas
            )
            if padding_size != self.num_replicas:
                # Repeat batches cyclically for padding
                padding_batches = []
                for i in range(padding_size):
                    padding_batches.append(
                        all_batches[i % len(all_batches)]
                    )
                all_batches.extend(padding_batches)
            self.total_size = len(all_batches)

        self.num_samples = self.total_size // self.num_replicas

        # Select batches for this rank
        self.subset = all_batches[
            self.rank:self.total_size:self.num_replicas
        ]

        assert len(self.subset) == self.num_samples, \
            f"Expected {self.num_samples} batches, got {len(self.subset)}"

    def __iter__(self) -> Iterator[List[int]]:
        """
        Iterate over batches assigned to this rank.

        Yields
        ------
        List[int]
            A batch of dataset indices assigned to this process.
        """
        return iter(self.subset)

    def __len__(self) -> int:
        """
        Return the number of batches for this rank.

        Returns
        -------
        int
            Number of batches assigned to this process.
        """
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch for this sampler.

        This ensures different shuffling across epochs in distributed
        training.

        Parameters
        ----------
        epoch : int
            The current epoch number.

        Notes
        -----
        This method should be called at the beginning of each epoch to
        ensure proper shuffling in distributed training.
        """
        self.epoch = epoch
        # Also set epoch for the underlying batch sampler if it supports it
        if hasattr(self.batch_sampler, 'set_epoch'):
            self.batch_sampler.set_epoch(epoch)
        # Update distributed batches with new epoch
        self._update_distributed_batches()

    def state_dict(self) -> Dict:
        """
        Return the state of the distributed sampler for checkpointing.

        Returns
        -------
        Dict
            Dictionary containing distributed sampler state with keys:
            - 'epoch': Current epoch number
            - 'seed': Random seed
            - 'batch_sampler_state': State of underlying batch sampler
              (if available)
        """
        state = {
            'epoch': self.epoch,
            'seed': self.seed,
        }

        # Include the underlying batch sampler's state
        if hasattr(self.batch_sampler, 'state_dict'):
            state['batch_sampler_state'] = self.batch_sampler.state_dict()

        return state

    def load_state_dict(self, state_dict: Dict) -> None:
        """
        Load the state of the distributed sampler from a checkpoint.

        Parameters
        ----------
        state_dict : Dict
            Dictionary containing distributed sampler state.

        Notes
        -----
        This method restores both the distributed sampler state and the
        underlying batch sampler state, then updates the batch distribution
        accordingly.
        """
        self.epoch = state_dict.get('epoch', 0)
        self.seed = state_dict.get('seed', self.seed)

        # Load the underlying batch sampler's state
        if 'batch_sampler_state' in state_dict and hasattr(
            self.batch_sampler, 'load_state_dict'
        ):
            self.batch_sampler.load_state_dict(
                state_dict['batch_sampler_state']
            )

        # Update distributed batches with restored state
        self._update_distributed_batches()


class StatefulDataLoader(torch.utils.data.DataLoader):
    """
    A DataLoader that implements state_dict and load_state_dict for
    resumable training with PyTorch Lightning.

    This is required when using gradient accumulation (update_freq > 1) or
    mid-epoch checkpointing to avoid warnings about non-resumable
    dataloaders.

    Parameters
    ----------
    *args
        Positional arguments passed to torch.utils.data.DataLoader.
    **kwargs
        Keyword arguments passed to torch.utils.data.DataLoader.

    Attributes
    ----------
    _batch_idx : int
        Current batch index for tracking iteration position.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._batch_idx = 0

    def state_dict(self) -> Dict:
        """
        Return the state of the DataLoader for checkpointing.

        Returns
        -------
        Dict
            Dictionary containing DataLoader state with keys:
            - 'batch_idx': Current batch index
            - 'batch_sampler_state': State of batch sampler (if available)
        """
        state = {
            'batch_idx': self._batch_idx,
        }

        # Save batch_sampler state if it supports state_dict
        if hasattr(self.batch_sampler, 'state_dict'):
            state['batch_sampler_state'] = self.batch_sampler.state_dict()

        return state

    def load_state_dict(self, state_dict: Dict) -> None:
        """
        Load the state of the DataLoader from a checkpoint.

        Parameters
        ----------
        state_dict : Dict
            Dictionary containing DataLoader state.

        Notes
        -----
        This method restores both the DataLoader's batch index and the
        underlying batch sampler's state if available, enabling resumable
        training from checkpoints.
        """
        self._batch_idx = state_dict.get('batch_idx', 0)

        # Load batch_sampler state if available
        if 'batch_sampler_state' in state_dict and hasattr(
            self.batch_sampler, 'load_state_dict'
        ):
            self.batch_sampler.load_state_dict(
                state_dict['batch_sampler_state']
            )
