"""
CFM64 Datasets — Block-aware dataset adapters for raw data.

Blocks are defined by **byte size**, not item count. Each block contains a
variable number of complete records packed up to
``block_size_bytes`` (defaults to ``BLOCK_SIZE_BYTES``; pass the value
``auto-fio`` reports for your storage device to tune blocks to the hardware).
A record larger than the budget occupies its own block.

Supported modalities:
- **TextBlockDataset** — Raw text and CSV records with one index entry per block.

Other modalities (images, etc.) are reserved for a future version.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import tempfile
import threading
from abc import ABC, abstractmethod
from typing import Any, BinaryIO, Callable, Iterator

from cfm64.constants import BLOCK_SIZE_BYTES

logger = logging.getLogger(__name__)


def _csv_records(stream: BinaryIO) -> Iterator[bytes]:
    """Frame comma-separated, double-quoted records and preserve their exact bytes."""
    parts: list[bytes] = []
    quoted = False
    # Universal newline detection handles CR-only files without reading the whole
    # file as one line. Latin-1 maps every byte to one code point reversibly.
    lines = io.TextIOWrapper(stream, encoding="latin-1", newline="")
    try:
        for raw in lines:
            line = raw.encode("latin-1")
            pos = 0
            while (quote := line.find(b'"', pos)) >= 0:
                pos = quote + 1
                if quoted:
                    if line[pos:pos + 1] == b'"':
                        pos += 1  # Escaped double quote inside a field.
                    else:
                        quoted = False
                elif (quote == 0 or line[quote - 1:quote] == b","
                      or (quote == 3 and line.startswith(b"\xef\xbb\xbf"))):
                    quoted = True
            if quoted:
                parts.append(line)
            elif parts:
                parts.append(line)
                yield b"".join(parts)
                parts.clear()
            else:
                yield line
        if quoted:
            raise ValueError("Unterminated quoted CSV record")
    finally:
        lines.detach()  # The caller owns the binary stream.


def _validate_block_size(block_size_bytes: int) -> int:
    """Validate a block-size argument and return it.

    The block size is the byte budget each block is packed up to — the unit of
    both transfer and shuffle. It should be the value ``auto-fio`` reports for
    the target storage device (run once per machine, then pass it in).
    """
    if not isinstance(block_size_bytes, int) or isinstance(block_size_bytes, bool):
        raise TypeError(
            f"block_size_bytes must be an int, got {type(block_size_bytes).__name__}"
        )
    if block_size_bytes <= 0:
        raise ValueError(f"block_size_bytes must be positive, got {block_size_bytes}")
    return block_size_bytes


# ---------------------------------------------------------------------------
# Abstract Base
# ---------------------------------------------------------------------------

class BlockDataset(ABC):
    """Abstract base class for byte-block-aware datasets.

    Blocks are sized by **bytes** (``block_size_bytes``), so each block
    may contain a different number of items. Subclasses must implement
    ``__len__``, ``dataset_memory_size``, ``num_blocks``, ``load_block``,
    and ``get_item``, and set ``self._block_size_bytes``.
    """

    _block_size_bytes: int = BLOCK_SIZE_BYTES

    @property
    def block_size_bytes(self) -> int:
        """Byte budget each block is packed up to (transfer + shuffle unit)."""
        return self._block_size_bytes

    @abstractmethod
    def __len__(self) -> int:
        """Total number of samples in the dataset."""

    @property
    @abstractmethod
    def dataset_memory_size(self) -> int:
        """Total dataset size in bytes (on-disk)."""

    @property
    @abstractmethod
    def num_blocks(self) -> int:
        """Number of record-aligned storage blocks."""

    @abstractmethod
    def load_block(self, block_id: int) -> Any:
        """Load all raw data for *block_id* from storage."""

    @abstractmethod
    def get_item(self, block_data: Any, offset: int) -> Any:
        """Extract a single item from loaded block data."""

    def load_block_items(self, block_id: int) -> list[Any]:
        """Load a block and return all items ready for consumption.

        Combines ``load_block`` and ``get_item`` into a single call,
        which is what the :class:`~cfm64.loader.CFM64Loader` uses to
        populate the shuffle buffer.
        """
        block_data = self.load_block(block_id)
        return [self.get_item(block_data, i) for i in range(len(block_data))]

    @property
    def checkpoint_layout(self) -> dict:
        """Adapters can extend this with an identity for their data and record boundaries."""
        return {"num_blocks": self.num_blocks, "block_size_bytes": self.block_size_bytes}


# ---------------------------------------------------------------------------
# Raw Text / CSV
# ---------------------------------------------------------------------------

class TextBlockDataset(BlockDataset):
    """Raw text/CSV dataset — byte-block seeking with line-aligned boundaries.

    Builds (or loads from cache) a bounded **Block Index Table** storing only
    the byte boundaries and sample counts for each ~7 MB block. Line breaks
    are parsed dynamically in RAM when each block buffer is loaded.

    Index memory scales with the number of blocks.

    Parameters
    ----------
    path : str
        Path to the text/CSV file.
    transform : callable, optional
        Applied to each raw line (``bytes``) when ``get_item`` is called.
    has_header : bool
        If ``True``, the first line is skipped.
    block_size_bytes : int, optional
        Byte budget per block (transfer + shuffle unit). Defaults to the
        package constant ``BLOCK_SIZE_BYTES``. Pass the value ``auto-fio``
        reports for your storage device to tune blocks to the hardware.
    record_format : str, optional
        Use "text" for LF-delimited bytes or "csv" for comma-separated,
        double-quoted records. The .csv extension selects CSV by default.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        transform: Callable | None = None,
        has_header: bool = False,
        block_size_bytes: int = BLOCK_SIZE_BYTES,
        record_format: str | None = None,
    ) -> None:
        self.path = os.fspath(path)
        self.transform = transform
        self.has_header = has_header
        self._block_size_bytes = _validate_block_size(block_size_bytes)
        if record_format is None:
            record_format = "csv" if self.path.lower().endswith(".csv") else "text"
        if record_format not in ("csv", "text"):
            raise ValueError("record_format must be 'text' or 'csv'")
        self._record_format = record_format

        # Block Table: list of (start_byte, end_byte, line_count)
        # Bounded O(num_blocks) state footprint (solves Critique 1).
        self._block_table: list[tuple[int, int, int]] = []
        with open(self.path, "rb") as source:
            stat = os.fstat(source.fileno())
            self._source_stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            self._file_size = stat.st_size
            header_record = next(self._records(source), b"") if has_header else b""
            self._data_start = len(header_record)
            self._build_or_load_block_table(source, header_record)

        self._dataset_size = sum(b[2] for b in self._block_table)

        # Memory size = bytes spanned by data lines
        self._memory_size = sum(b[1] - b[0] for b in self._block_table)
        self._num_blocks = len(self._block_table)

        # Persistent file handle per worker thread
        self.thread_local = threading.local()

        logger.info(
            f"TextBlockDataset: {self._dataset_size} lines, "
            f"{self._memory_size / (1024**2):.1f} MB, "
            f"{self._num_blocks} blocks"
        )

    # -- Indexing & Block Boundary Scanning ---------------------------------

    def _records(self, stream: BinaryIO) -> Iterator[bytes]:
        return _csv_records(stream) if self._record_format == "csv" else iter(stream)

    def _scan_block_boundaries(
        self, source: BinaryIO, header_record: bytes
    ) -> list[tuple[int, int, int]]:
        start = end = self._data_start
        source.seek(start)
        source_digest = hashlib.sha256(header_record)
        table = []
        count = 0
        for record in self._records(source):
            source_digest.update(record)
            if count and end + len(record) - start > self.block_size_bytes:
                table.append((start, end, count))
                start, count = end, 0
            end += len(record)
            count += 1
        if count:
            table.append((start, end, count))
        if end != self._file_size:
            raise OSError("Source file size changed while indexing")
        self._source_digest = source_digest.hexdigest()
        return table

    def _write_index_cache(self, idx_path: str, header: bytes) -> None:
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(idx_path) or ".",
                                             delete=False) as f:
                temporary_path = f.name
                f.write(header)
                digest = hashlib.sha256(header)
                for start, end, count in self._block_table:
                    row = f"{start},{end},{count}\n".encode("ascii")
                    f.write(row)
                    digest.update(row)
                digest.update(self._source_digest.encode("ascii"))
                f.write(f"# end {self._source_digest} {digest.hexdigest()}\n".encode("ascii"))
            os.replace(temporary_path, idx_path)
            temporary_path = None
        except OSError as exc:
            logger.warning(f"Could not write index cache {idx_path}: {exc}")
        finally:
            if temporary_path is not None:
                os.unlink(temporary_path)

    def _read_index_cache(self, idx_path: str, header: bytes) -> bool:
        table = []
        cursor = self._data_start
        digest = hashlib.sha256(header)
        with open(idx_path, "rb") as f:
            if f.readline() != header:
                return False
            for row in f:
                if row.startswith(b"# end "):
                    _, _, source_digest, checksum = row.split()
                    digest.update(source_digest)
                    if (cursor != self._file_size or f.read(1)
                            or checksum != digest.hexdigest().encode("ascii")):
                        return False
                    self._block_table = table
                    self._source_digest = source_digest.decode("ascii")
                    return True
                start, end, count = map(int, row.split(b","))
                if start != cursor or not start < end <= self._file_size or count <= 0:
                    return False
                table.append((start, end, count))
                cursor = end
                digest.update(row)
        return False

    def _build_or_load_block_table(self, source: BinaryIO, header_record: bytes) -> None:
        idx_path = self.path + ".idx.txt"
        header = (
            f"# CFM64_BLOCK_INDEX v3 {self._source_stamp} {self.block_size_bytes} "
            f"{self._record_format} {int(self.has_header)} {self._data_start}\n"
        ).encode("ascii")
        try:
            if self._read_index_cache(idx_path, header):
                return
        except (OSError, ValueError):
            pass  # Missing, unreadable and malformed caches are all rebuildable.
        self._block_table = self._scan_block_boundaries(source, header_record)
        self._check_source(source)
        self._write_index_cache(idx_path, header)

    def _check_source(self, source: BinaryIO) -> None:
        stat = os.fstat(source.fileno())
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != self._source_stamp:
            raise OSError("Source file changed after its block layout was indexed")

    @property
    def checkpoint_layout(self) -> dict:
        return {**super().checkpoint_layout, "source_sha256": self._source_digest,
                "record_format": self._record_format, "has_header": self.has_header,
                "index_version": 3}

    # -- Properties & Backward Compatibility --------------------------------

    @property
    def block_table(self) -> list[tuple[int, int, int]]:
        """List of (start_byte, end_byte, line_count) for all blocks."""
        return self._block_table

    @property
    def block_offsets(self) -> list[int]:
        """Byte offsets of all block starts."""
        return [b[0] for b in self._block_table]

    @property
    def offsets(self) -> list[int]:
        """Backward-compatible alias for block start byte offsets (O(1) memory per sample)."""
        return self.block_offsets

    @property
    def _block_ranges(self) -> list[tuple[int, int]]:
        """Block byte ranges (start_byte, end_byte) for backwards compatibility."""
        return [(b[0], b[1]) for b in self._block_table]

    # -- File Handle --------------------------------------------------------

    def close(self) -> None:
        """Release this thread's read handle. A subsequent read reopens it."""
        if hasattr(self.thread_local, "handle"):
            self.thread_local.handle.close()
            del self.thread_local.handle

    def _get_file_handle(self):
        if not hasattr(self, "thread_local"):
            self.thread_local = threading.local()
        if not hasattr(self.thread_local, "handle"):
            self.thread_local.handle = open(self.path, "rb")
        return self.thread_local.handle

    # -- BlockDataset Interface ---------------------------------------------

    def __len__(self) -> int:
        return self._dataset_size

    @property
    def dataset_memory_size(self) -> int:
        return self._memory_size

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    def load_block(self, block_id: int) -> list[bytes]:
        """Load all lines belonging to *block_id* by reading the chunk and splitting in RAM."""
        start_byte, end_byte, count = self._block_table[block_id]
        bytes_to_read = end_byte - start_byte
        if bytes_to_read <= 0:
            return []

        f = self._get_file_handle()
        f.seek(start_byte)
        chunk = f.read(bytes_to_read)

        self._check_source(f)
        records = list(self._records(io.BytesIO(chunk)))
        if len(chunk) != bytes_to_read or len(records) != count:
            raise OSError(f"Block {block_id} does not match its record index")
        return records

    def get_item(self, block_data: list[bytes], offset: int) -> Any:
        line = block_data[offset]
        if self.transform is not None:
            line = self.transform(line)
        return line
