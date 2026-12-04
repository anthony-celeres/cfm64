"""
CFM64 — Celeres-Feistel Mix 64

Constant-memory shuffling and I/O-efficient data loading for deep learning.

CFM64 computes the block visit order from the seed and epoch in constant state.
The standalone shuffler yields positions. The training loader reads text records
and hands their batches to its caller.

Architecture
------------
The loader reads contiguous blocks and shuffles records inside each block with
a seeded NumPy permutation by default. Its memory includes a per-block index,
block buffers, and the current batch.

Quick Start
-----------
    >>> from cfm64 import CFM64Loader, TextBlockDataset
    >>> dataset = TextBlockDataset("train.csv", has_header=True)
    >>> loader = CFM64Loader(dataset, batch_size=64, seed=42)
    >>> for epoch in range(100):
    ...     loader.set_epoch(epoch)
    ...     for batch in loader:
    ...         train(batch)
"""

__version__ = "0.1.0"

# Constants ----------------------------------------------------------------
from cfm64.constants import BLOCK_SIZE_BYTES

# Dataset adapters ---------------------------------------------------------
from cfm64.datasets import (
    BlockDataset,
    TextBlockDataset,
)

# I/O pipeline -------------------------------------------------------------
from cfm64.loader import CFM64Loader

# Core algorithm -----------------------------------------------------------
from cfm64.shuffle import CFM64Shuffle, FeistelPermutation, SplitMix64

__all__ = [
    # Constants
    "BLOCK_SIZE_BYTES",
    # Core
    "SplitMix64",
    "FeistelPermutation",
    "CFM64Shuffle",
    # Datasets
    "BlockDataset",
    "TextBlockDataset",
    # I/O
    "CFM64Loader",
]
