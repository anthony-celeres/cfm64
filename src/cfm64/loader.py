"""
CFM64 Loader — block-sequential data loading with hybrid shuffling.

The 7 MB fio-derived block is the unit of **both** disk transfer and shuffling:

1. **Block order (Level 1 — Storage):** A Feistel permutation over block IDs
   randomises the order blocks are read from disk each epoch — sequential I/O
   *within* each block, pseudo-random order *across* blocks. Provides O(1) state
    block-order state independent of dataset size.

2. **Intra-block shuffle (Level 2 — Memory):** Once a block is loaded into RAM,
   items are shuffled in-memory via deterministic Fisher-Yates permutation
   (hybrid mode). This eliminates redundant cryptographic Feistel network arithmetic
   over in-RAM arrays. The permutation array scales with records per block.

Both levels ensure **every item is yielded exactly once per epoch**. Epoch transitions
are O(1): a new seed is derived from the base seed and epoch number — no data is moved
and no permutation array is stored.

Key-derivation tags (frozen — never change)::

    _BLOCK_TAG        = 0xB10C_0000_0000_0000   # block-order key
    _INTRA_BLOCK_TAG  = 0x1B0C_0000_0000_0000   # intra-block shuffle key
"""

from __future__ import annotations

import concurrent.futures
import logging
from typing import Any, Iterator

import numpy as np

# NOTE: torch is an *optional* dependency (see pyproject `[project.optional-
# dependencies]`). It is imported lazily inside iteration so that
# ``import cfm64`` — and everything except batch collation — works without it.
from cfm64.datasets import BlockDataset
from cfm64.shuffle import FeistelPermutation, SplitMix64

logger = logging.getLogger(__name__)

# Key-derivation tags — frozen, never change.
_BLOCK_TAG: int = 0xB10C_0000_0000_0000
_INTRA_BLOCK_TAG: int = 0x1B0C_0000_0000_0000


class CFM64Loader:
    """Block-sequential hybrid data loader for PyTorch.

    Blocks are visited in Feistel-permuted order, and each block's items are
    shuffled in RAM before being emitted as batches. Memory includes the dataset's
    block index, current and prefetched records, and a batch under construction.

    Parameters
    ----------
    dataset : BlockDataset
        A byte-block-aware dataset adapter.
    batch_size : int
        Samples per batch.
    seed : int
        Base random seed.
    rounds : int
        Feistel rounds for the block-order permutation (default 4).
    intra_shuffle : str
        Intra-block shuffling strategy: ``"hybrid"`` (default, fast deterministic
        in-RAM permutation) or ``"feistel"`` (ablation mode using FeistelPermutation).

    Examples
    --------
    >>> from cfm64 import CFM64Loader, TextBlockDataset
    >>> dataset = TextBlockDataset("train.csv", has_header=True)
    >>> loader = CFM64Loader(dataset, batch_size=64, seed=42)
    >>> for epoch in range(100):
    ...     loader.set_epoch(epoch)   # O(1)
    ...     for batch in loader:
    ...         train(batch)
    """

    def __init__(
        self,
        dataset: BlockDataset,
        batch_size: int = 32,
        seed: int = 42,
        rounds: int = 4,
        block_shuffle: str = "feistel",
        intra_shuffle: str = "hybrid",
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0 (got {batch_size})")
        if rounds <= 0:
            raise ValueError("rounds must be positive")
        if block_shuffle not in ("feistel", "fisher_yates"):
            raise ValueError("block_shuffle must be 'feistel' or 'fisher_yates'")
        if intra_shuffle not in ("hybrid", "feistel"):
            raise ValueError("intra_shuffle must be 'hybrid' or 'feistel'")

        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.rounds = rounds
        self.block_shuffle = block_shuffle
        self.intra_shuffle = intra_shuffle
        self._epoch = 0
        self._order_version = 2
        self._closed = False
        self._next_position = (0, 0)
        self._resume_position = (0, 0)
        self._iteration = 0

        if len(dataset) == 0 or dataset.num_blocks == 0:
            logger.warning(
                "CFM64Loader initialized on an empty dataset — "
                "no batches will be produced."
            )

        logger.info(
            f"Initialized CFM64Loader: {len(dataset)} items, "
            f"batch_size={batch_size}, num_blocks={dataset.num_blocks}, "
            f"block_shuffle={block_shuffle}, intra_shuffle={intra_shuffle}"
        )

        # Dedicated ThreadPoolExecutors: one reads/prefetches the next block
        # while the current block is being extracted and shuffled.
        self._io_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="CFM_IOWorker"
        )
        self._process_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="CFM_ProcessWorker"
        )

    def shutdown(self) -> None:
        """Shut down background executors and cleanly close worker handles."""
        def _close_worker_handle():
            if hasattr(self.dataset, "close"):
                self.dataset.close()

        if not self._closed:
            self._closed = True
            try:
                self._io_executor.submit(_close_worker_handle).result()
                self._process_executor.submit(_close_worker_handle).result()
            finally:
                self._io_executor.shutdown(wait=True)
                self._process_executor.shutdown(wait=True)

    # -- epoch management ---------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        """Derive a new shuffle order for *epoch*.  O(1) operation."""
        self._epoch = epoch
        self._iteration += 1
        self._next_position = self._resume_position = (0, 0)

    # -- iteration ----------------------------------------------------------

    def __len__(self) -> int:
        """Number of batches per epoch."""
        n = len(self.dataset)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Any]:
        """Iterate all items exactly once, shuffled via the two-level scheme."""
        yield from self._iterate_batches()

    def _iterate_batches(self) -> Iterator[Any]:
        num_blocks = self.dataset.num_blocks
        self._iteration += 1
        iteration = self._iteration
        start_block, start_offset = self._resume_position
        self._next_position = self._resume_position
        self._resume_position = (0, 0)
        if start_block == num_blocks:
            return

        # torch is only needed to collate batches — import it lazily so the
        # rest of the package does not require torch to be installed.
        from torch.utils.data import default_collate

        # Derive epoch-specific keys.
        derive = SplitMix64.epoch_key if self._order_version == 2 else SplitMix64.derive_key
        epoch_key = derive(self.seed, self._epoch)
        block_key = SplitMix64.derive_key(epoch_key, _BLOCK_TAG)
        intra_key_base = SplitMix64.derive_key(epoch_key, _INTRA_BLOCK_TAG)

        # Level 1: Block loading order (storage dispatch).
        if self.block_shuffle == "feistel":
            block_perm = FeistelPermutation(block_key, num_blocks, self.rounds)
            def get_block_id(pos: int) -> int:
                return block_perm.permute(pos)
        else:
            # Traditional non-cryptographic Fisher-Yates array permutation
            block_rng = np.random.default_rng(block_key & 0xFFFF_FFFF_FFFF_FFFF)
            block_order = block_rng.permutation(num_blocks)
            def get_block_id(pos: int) -> int:
                return int(block_order[pos])

        def fetch_block(position: int) -> Any:
            block_id = get_block_id(position)
            return self.dataset.load_block(block_id)

        def process_block(
            position: int, fut: concurrent.futures.Future
        ) -> list[Any]:
            try:
                block_data = fut.result()
                return [
                    self.dataset.get_item(block_data, j)
                    for j in range(len(block_data))
                ]
            except Exception as exc:  # attach block context, then re-raise
                block_id = get_block_id(position)
                raise RuntimeError(
                    f"CFM64Loader failed while loading/processing block "
                    f"{block_id} (visit position {position})"
                ) from exc

        current_batch: list[Any] = []

        def schedule_block(position: int) -> concurrent.futures.Future:
            io_future = self._io_executor.submit(fetch_block, position)
            return self._process_executor.submit(process_block, position, io_future)

        def collate_at(next_position: tuple[int, int]) -> Any:
            batch = default_collate(current_batch)
            # Independently created iterators may overlap. Only the most recently
            # started iteration owns the loader's public checkpoint.
            if self._iteration == iteration:
                self._next_position = next_position
            return batch

        proc_fut = schedule_block(start_block)
        for i in range(start_block, num_blocks):
            items = proc_fut.result()

            # Kick off the next block before shuffling/emitting the current one.
            if i + 1 < num_blocks:
                proc_fut = schedule_block(i + 1)

            n_items = len(items)
            offset = start_offset if i == start_block else 0
            if offset and offset >= n_items:
                raise ValueError("Checkpoint offset is outside its block")
            if n_items == 0:
                continue

            # Level 2 (Intra-Block Shuffle — Critique 2 resolution):
            # When the ~7 MB block is resident in RAM, applying a 4-round cryptographic
            # Feistel network adds CPU overhead with no memory benefit.
            # Default "hybrid" mode uses deterministic fast in-memory permutation.
            intra_key = SplitMix64.derive_key(intra_key_base, i)

            if self.intra_shuffle == "feistel":
                item_perm = FeistelPermutation(intra_key, n_items, self.rounds)
                count = n_items - offset
                perm = (
                    item_perm.permute_range_u32(count, start=offset)
                    if n_items < 2**32
                    else item_perm.permute_range(count, start=offset)
                )
                indices = iter(perm)
            else:
                rng = np.random.default_rng(intra_key & 0xFFFF_FFFF_FFFF_FFFF)
                indices = iter(rng.permutation(n_items)[offset:])

            for position, index in enumerate(indices, start=offset + 1):
                current_batch.append(items[index])
                if len(current_batch) == self.batch_size:
                    next_position = (i + 1, 0) if position == n_items else (i, position)
                    batch = collate_at(next_position)
                    current_batch = []
                    yield batch

        if current_batch:
            yield collate_at((num_blocks, 0))
        elif self._iteration == iteration:
            self._next_position = (num_blocks, 0)

    # -- checkpointing ------------------------------------------------------

    def get_state(self) -> dict:
        """Save the next delivery position of the most recently started iteration."""
        return {
            "seed": self.seed,
            "epoch": self._epoch,
            "order_version": self._order_version,
            "rounds": self.rounds,
            "next_position": self._next_position,
            "layout": self.dataset.checkpoint_layout,
            "dataset_size": len(self.dataset),
            "batch_size": self.batch_size,
            "block_shuffle": self.block_shuffle,
            "intra_shuffle": self.intra_shuffle,
        }

    @classmethod
    def from_checkpoint(
        cls, checkpoint: dict, dataset: BlockDataset, **kwargs: Any
    ) -> CFM64Loader:
        """Restore a loader from a checkpoint dict.

        Raises
        ------
        ValueError
            If the checkpoint's ``dataset_size`` does not match *dataset*; the
            shuffle order is only reproducible against the original dataset.
        """
        ckpt_size = checkpoint.get("dataset_size")
        if ckpt_size is not None and ckpt_size != len(dataset):
            raise ValueError(
                f"Checkpoint dataset_size ({ckpt_size}) does not match the "
                f"provided dataset ({len(dataset)}); the shuffle order would "
                f"not be reproducible. Restore against the original dataset."
            )
        if "layout" in checkpoint and checkpoint["layout"] != dataset.checkpoint_layout:
            raise ValueError("Checkpoint does not match the dataset block layout")
        version = checkpoint.get("order_version", 1)
        if version not in (1, 2):
            raise ValueError("Unsupported shuffle order version")
        block, offset = checkpoint.get("next_position", (0, 0))
        if (type(block) is not int or type(offset) is not int or offset < 0
                or not 0 <= block <= dataset.num_blocks
                or (block == dataset.num_blocks and offset)):
            raise ValueError("Invalid checkpoint position")
        if "rounds" in checkpoint:
            if kwargs.get("rounds", checkpoint["rounds"]) != checkpoint["rounds"]:
                raise ValueError("Requested rounds differ from the checkpoint")
        kwargs.setdefault("rounds", checkpoint.get("rounds", 4))
        loader = cls(
            dataset=dataset,
            batch_size=checkpoint.get("batch_size", 32),
            seed=checkpoint["seed"],
            block_shuffle=checkpoint.get("block_shuffle", "feistel"),
            intra_shuffle=checkpoint.get("intra_shuffle", "hybrid"),
            **kwargs,
        )
        loader.set_epoch(checkpoint["epoch"])
        loader._order_version = version
        loader._next_position = loader._resume_position = (block, offset)
        return loader

    # -- diagnostics --------------------------------------------------------

    def get_io_stats(self) -> dict:
        """Return logical read estimates. Legacy seek keys alias these estimates."""
        n = len(self.dataset)
        nb = self.dataset.num_blocks
        return {
            "dataset_size": n,
            "dataset_memory_mb": self.dataset.dataset_memory_size / (1024**2),
            "num_blocks": nb,
            "block_size_mb": self.dataset.block_size_bytes / (1024**2),
            "logical_block_reads_per_epoch": nb,
            "logical_sample_reads_if_random": n,
            "seeks_per_epoch": nb,
            "seeks_random_shuffle": n,
            "seek_reduction": n / nb if nb > 0 else 1,
            "block_shuffle": self.block_shuffle,
            "intra_shuffle": self.intra_shuffle,
        }
