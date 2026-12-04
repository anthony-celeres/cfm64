# CFM64 — Celeres-Feistel Mix 64

**Cryptography-Based Index Permutation with Block-Sequential Access for Textual Data Loading Optimization and Its Impact on Text Classification Accuracy**

> Undergraduate thesis · Anthony L. Celeres · Visayas State University (2026)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The Problem

Training large models requires shuffling billions of samples every epoch.
Traditional shuffling creates two scaling bottlenecks:

| | Fisher-Yates Shuffle | CFM64 |
|---|---|---|
| **Order generation** | O(N) stored sample indices | O(1) state for computing block IDs |
| **Logical reads per epoch** | One request per sample with a per-sample reader | One contiguous request per block |
| **Epoch initialisation** | O(N) permutation | **O(1) key derivation** |
| **Checkpoint contents** | Depends on the sampler | Shuffle settings, dataset layout identity and next delivery position |

## How It Works

The index-only shuffler uses Feistel permutations for both levels. The training
loader uses Feistel for block order and defaults to a seeded NumPy permutation
inside each block. Its memory includes the block index, prefetched records and
the current block's offsets.

```
Level 1 — Block Order               Level 2 — Intra-Block
┌──────────────────────┐            ┌──────────────────────┐
│ Block 0 ──────►  B3  │            │ Offset 0 ──────► O4  │
│ Block 1 ──────►  B0  │            │ Offset 1 ──────► O2  │
│ Block 2 ──────►  B4  │            │ Offset 2 ──────► O0  │
│  ...                 │            │   ...                │
│ Block N ──────►  B1  │            │ Offset B ──────► O3  │
└──────────────────────┘            └──────────────────────┘
  Shuffles WHICH blocks               Shuffles items WITHIN
  to read from disk                    each block (in RAM)
```

The disk reads stay **sequential within each block** (minimising seeks),
while items are shuffled **both across blocks and within each block** every
epoch. This is *block-level* shuffling, not a global permutation — see
[Scope & Status](#scope--status).

---

## Quick Start

### Install

```bash
pip install cfm64
```

### Basic Usage

```python
from cfm64 import CFM64Shuffle

shuffler = CFM64Shuffle(dataset_size=100_000, block_size=1024, seed=42)

for epoch in range(100):
    shuffler.set_epoch(epoch)
    for block_id, offset, global_idx in shuffler:
        sample = dataset[global_idx]
```

### Full I/O-Optimised Loader

```python
from cfm64 import CFM64Loader, TextBlockDataset

dataset = TextBlockDataset("train.csv", has_header=True)
loader = CFM64Loader(dataset, batch_size=64, seed=42)

for epoch in range(100):
    loader.set_epoch(epoch)
    for batch in loader:
        train(batch)
loader.shutdown()
```

The loader opens the corpus read-only. When the directory is writable, it caches
block boundaries, counts and validation metadata. Plain text uses LF-delimited
records, preserving the original bytes including CRLF. Files ending in
`.csv` support comma-separated fields, double-quote escaping and multiline
records. Pass `record_format="text"` or `"csv"` to override detection. A record
larger than the block budget occupies its own block.

To resume training, save `loader.get_state()` alongside the model after a
completed training step. Construct `CFM64Loader.from_checkpoint(state, dataset)`
and iterate it directly. Calling `set_epoch()` starts that epoch from its first
record. A checkpoint after the final batch restores an empty remainder. Record
order is reproducible with the same data, settings and software. Applications
using stochastic transforms must also manage their transform state.

New checkpoints record the shuffle order version. Older loader checkpoints
restart at the saved epoch boundary using legacy key derivation and the supplied
dataset layout. Older three-value shuffler checkpoints recover the saved order
with the default four rounds. Their sole saved seed becomes the base for later
epochs. Existing block indexes are rebuilt on first use.

### Tuning the block size to your storage

The block size is the unit of both transfer and shuffle, and its optimum depends
on the storage device. It defaults to `BLOCK_SIZE_BYTES` (7 MB), but you can
override it per dataset. Measure the right value **once per machine** with the
companion [auto-fio](https://github.com/anthony-celeres/auto-fio) tool and pass
it in — no runtime coupling, fully reproducible:

```python
import auto_fio
from cfm64 import TextBlockDataset

bs = auto_fio.optimal_block_size("/data/train")          # bytes, measured once
dataset = TextBlockDataset("/data/train.csv", block_size_bytes=bs)
```

---

## Scope & Status

CFM64 is an active undergraduate thesis; this repository is the implementation.
Experimental results (throughput, accuracy, memory) are produced separately and
are **not** included in this repository.

**What CFM64 targets:** text data loading on a single machine with NVMe/SSD
storage — the only modality this version ships (`TextBlockDataset`). Image,
network (S3/NFS), distributed, and billion-scale scenarios are design goals
reserved for future versions, not part of the current release or evaluation.

**Shuffle scope.** CFM64 performs *block-level* shuffling: Level-1 randomises
block visit order and Level-2 shuffles within each ~7 MB block. Most batches
therefore draw from a single block, so per-batch diversity is lower than a
global Fisher–Yates shuffle. This is sound when the on-disk data is **not**
ordered by label; a dataset sorted by class should be shuffled once on disk
first.

---

## Architecture

```
src/cfm64/
├── __init__.py       # Public API surface
├── shuffle.py        # Core: SplitMix64, FeistelPermutation, CFM64Shuffle
├── loader.py         # Full I/O-optimised loader
├── datasets.py       # Block-aware dataset adapters
└── ext/              # C++ native extension (pybind11)
    ├── __init__.py
    ├── bindings.cpp
    └── include/cfm64/
        ├── cfm64.hpp       # Umbrella header
        ├── splitmix64.hpp  # SplitMix64 PRNG
        ├── feistel.hpp     # Feistel network permutation
        └── shuffle.hpp     # Two-level block shuffler
```

### Algorithm

```
Input index X
├── Split into (Left, Right) halves
├── For r = 0 to 3:                          (4 Feistel rounds)
│   ├── F = SplitMix64.hash(RoundKey[r], Right) & half_mask
│   ├── new_LEFT  = Right
│   └── new_RIGHT = (Left ⊕ F) & half_mask
├── Combine: result = (Left << half_bits) | Right
└── Cycle walk: if result >= N, re-apply
```

---

## Citation

```bibtex
@thesis{cfm642026,
  title   = {Cryptography-Based Index Permutation with Block-Sequential
             Access for Textual Data Loading Optimization and Its Impact
             on Text Classification Accuracy},
  author  = {Celeres, Anthony L.},
  year    = {2026},
  school  = {Visayas State University},
}
```

---

## License

MIT — see [LICENSE](LICENSE).

## References

1. Steele, G. L., Lea, D., & Flood, C. H. (2014). *Fast splittable pseudorandom number generators.* OOPSLA 2014.
2. Black, J., & Rogaway, P. (2002). *Ciphers with arbitrary finite domains.* CT-RSA 2002.
3. Morris, B., Rogaway, P., & Stegers, T. (2009). *How to encipher messages on a small domain.* CRYPTO 2009.

