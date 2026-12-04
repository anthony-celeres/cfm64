"""
Optional PyOpenCL GPU/Accelerator backend for CFM64 Feistel permutation.

Requires ``pyopencl`` (``pip install cfm64[opencl]``).
Follows a compile-once, zero-input-buffer design: only scalar domain
parameters and round keys are passed to the device.
"""

from __future__ import annotations

import numpy as np
import pyopencl as cl

from cfm64.shuffle import SplitMix64

_KERNEL_SRC = """
inline ulong splitmix64_hash(ulong key, ulong data) {
    ulong z = key ^ data;
    z += 0x9e3779b97f4a7c15UL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}

__kernel void feistel_permute_u64(
    __global ulong *out,
    const ulong start,
    const ulong domain_size,
    const uint right_bits,
    const ulong left_mask,
    const ulong right_mask,
    const uint rounds,
    __global const ulong *round_keys)
{
    ulong gid = (ulong)get_global_id(0);
    if (domain_size <= 1UL) {
        out[gid] = 0UL;
        return;
    }

    ulong result = start + gid;
    do {
        ulong left = result >> right_bits;
        ulong right = result & right_mask;
        for (uint r = 0; r < rounds; ++r) {
            if ((r & 1u) == 0u) {
                left = (left ^ splitmix64_hash(round_keys[r], right)) & left_mask;
            } else {
                right = (right ^ splitmix64_hash(round_keys[r], left)) & right_mask;
            }
        }
        result = (left << right_bits) | right;
    } while (result >= domain_size);

    out[gid] = result;
}

__kernel void feistel_permute_u32(
    __global uint *out,
    const ulong start,
    const ulong domain_size,
    const uint right_bits,
    const ulong left_mask,
    const ulong right_mask,
    const uint rounds,
    __global const ulong *round_keys)
{
    ulong gid = (ulong)get_global_id(0);
    if (domain_size <= 1UL) {
        out[gid] = 0u;
        return;
    }

    ulong result = start + gid;
    do {
        ulong left = result >> right_bits;
        ulong right = result & right_mask;
        for (uint r = 0; r < rounds; ++r) {
            if ((r & 1u) == 0u) {
                left = (left ^ splitmix64_hash(round_keys[r], right)) & left_mask;
            } else {
                right = (right ^ splitmix64_hash(round_keys[r], left)) & right_mask;
            }
        }
        result = (left << right_bits) | right;
    } while (result >= domain_size);

    out[gid] = (uint)result;
}

__kernel void feistel_permute_compute(
    __global ulong *partials,
    const ulong start,
    const ulong count,
    const ulong domain_size,
    const uint right_bits,
    const ulong left_mask,
    const ulong right_mask,
    const uint rounds,
    __global const ulong *round_keys)
{
    ulong gid = (ulong)get_global_id(0);
    ulong stride = (ulong)get_global_size(0);
    if (domain_size <= 1UL) {
        partials[gid] = 0UL;
        return;
    }

    ulong acc = 0UL;
    for (ulong i = gid; i < count; i += stride) {
        ulong result = start + i;
        do {
            ulong left = result >> right_bits;
            ulong right = result & right_mask;
            for (uint r = 0; r < rounds; ++r) {
                if ((r & 1u) == 0u) {
                    left = (left ^ splitmix64_hash(round_keys[r], right)) & left_mask;
                } else {
                    right = (right ^ splitmix64_hash(round_keys[r], left)) & right_mask;
                }
            }
            result = (left << right_bits) | right;
        } while (result >= domain_size);
        acc ^= result;
    }
    partials[gid] = acc;
}
"""

_U64 = 0xFFFF_FFFF_FFFF_FFFF


class OpenCLFeistelPermutation:
    """OpenCL-accelerated Feistel permutation over ``[0, domain_size)``."""

    def __init__(
        self,
        key: int,
        domain_size: int,
        rounds: int = 4,
        ctx: cl.Context | None = None,
        queue: cl.CommandQueue | None = None,
    ) -> None:
        self.key = key & _U64
        self.domain_size = domain_size
        self.rounds = rounds

        self.ctx = ctx if ctx is not None else cl.create_some_context(interactive=False)
        self.queue = queue if queue is not None else cl.CommandQueue(self.ctx)

        total_bits = 1 if domain_size <= 1 else (domain_size - 1).bit_length()
        left_bits = total_bits // 2
        self._right_bits = total_bits - left_bits
        self._left_mask = (1 << left_bits) - 1
        self._right_mask = (1 << self._right_bits) - 1

        round_keys = np.array(
            [SplitMix64.hash(self.key, r) for r in range(rounds)],
            dtype=np.uint64,
        )
        mf = cl.mem_flags
        self._rk_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=round_keys)

        prg = cl.Program(self.ctx, _KERNEL_SRC).build()
        self._k_u64 = cl.Kernel(prg, "feistel_permute_u64")
        self._k_u32 = cl.Kernel(prg, "feistel_permute_u32")
        self._k_compute = cl.Kernel(prg, "feistel_permute_compute")
        self._compute_workers = 4096
        self._partials = np.empty(self._compute_workers, dtype=np.uint64)
        self._partials_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, self._partials.nbytes)

    def permute_range(
        self,
        count: int,
        start: int = 0,
        dtype: str = "uint64",
    ) -> np.ndarray:
        """Compute permuted indices for ``[start, start + count)`` on OpenCL device."""
        if count == 0:
            np_dtype = np.uint32 if dtype == "uint32" else np.uint64
            return np.empty(0, dtype=np_dtype)

        use_u32 = dtype == "uint32"
        if use_u32 and self.domain_size > 2**32:
            raise ValueError("uint32 output requires domain_size <= 2^32")

        np_dtype = np.uint32 if use_u32 else np.uint64
        kernel = self._k_u32 if use_u32 else self._k_u64

        result = np.empty(count, dtype=np_dtype)
        out_buf = cl.Buffer(self.ctx, cl.mem_flags.WRITE_ONLY, result.nbytes)
        kernel(
            self.queue,
            (count,),
            None,
            out_buf,
            np.uint64(start),
            np.uint64(self.domain_size),
            np.uint32(self._right_bits),
            np.uint64(self._left_mask),
            np.uint64(self._right_mask),
            np.uint32(self.rounds),
            self._rk_buf,
        )
        cl.enqueue_copy(self.queue, result, out_buf)
        self.queue.finish()
        return result

    def permute_compute(self, count: int, start: int = 0) -> int:
        """Compute all ``count`` permutations on GPU without an O(N) output buffer."""
        if count == 0:
            return 0
        workers = min(self._compute_workers, count)
        self._k_compute(
            self.queue,
            (workers,),
            None,
            self._partials_buf,
            np.uint64(start),
            np.uint64(count),
            np.uint64(self.domain_size),
            np.uint32(self._right_bits),
            np.uint64(self._left_mask),
            np.uint64(self._right_mask),
            np.uint32(self.rounds),
            self._rk_buf,
        )
        cl.enqueue_copy(self.queue, self._partials[:workers], self._partials_buf)
        self.queue.finish()
        return int(np.bitwise_xor.reduce(self._partials[:workers]))
