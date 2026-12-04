/**
 * CFM64 Python Bindings (pybind11)
 *
 * Exposes the C++ core as `_cfm64_native` for use by the Python package.
 * The Python layer in `cfm64.shuffle` auto-detects and prefers these
 * native implementations when available.
 *
 * Build:
 *   pip install pybind11
 *   cd CFM64 && mkdir build && cd build
 *   cmake .. -DCFM64_BUILD_PYTHON=ON
 *   cmake --build .
 */

#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cfm64/cfm64.hpp>

namespace {

class PersistentThreadPool {
public:
    static PersistentThreadPool& instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    unsigned total_threads() const noexcept {
        return static_cast<unsigned>(workers_.size()) + 1u;
    }

    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
        const unsigned n_threads = total_threads();
        if (n_threads <= 1 || count == 0) {
            fn(0, count);
            return;
        }

        const size_t chunk = (count + n_threads - 1) / n_threads;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            task_ = [&](unsigned tid) {
                const size_t lo = static_cast<size_t>(tid) * chunk;
                if (lo < count) {
                    const size_t hi = std::min(lo + chunk, count);
                    fn(lo, hi);
                }
            };
            remaining_ = workers_.size();
            ++generation_;
        }
        cv_.notify_all();

        // Calling thread executes chunk 0
        const size_t hi0 = std::min(chunk, count);
        fn(0, hi0);

        std::unique_lock<std::mutex> lock(mtx_);
        done_cv_.wait(lock, [this]() { return remaining_ == 0; });
    }

private:
    PersistentThreadPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 4;
        unsigned n_threads = std::min(hw, 16u);
        for (unsigned i = 1; i < n_threads; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void worker_loop(unsigned tid) {
        size_t seen_gen = 0;
        while (true) {
            std::function<void(unsigned)> local_task;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_.wait(lock, [this, &seen_gen]() {
                    return stop_ || generation_ != seen_gen;
                });
                if (stop_) return;
                seen_gen = generation_;
                local_task = task_;
            }
            local_task(tid);
            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (--remaining_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::function<void(unsigned)> task_;
    size_t generation_ = 0;
    size_t remaining_ = 0;
    bool stop_ = false;
};

} // namespace

namespace py = pybind11;



// ============================================================================
// Python Module Definition
// ============================================================================

PYBIND11_MODULE(_cfm64_native, m) {
    m.doc() = R"doc(
CFM64 — Celeres-Feistel Mix 64 (Native C++ Extension)

High-performance C++ core for O(1)-memory shuffling.
This module is auto-detected by `cfm64.shuffle` when available.

Do not import directly — use `from cfm64 import CFM64Shuffle` instead.
)doc";

    // Version info
    m.attr("__version__") = CFM64_VERSION_STRING;



    // ========================================================================
    // SplitMix64 — Core PRNG
    // ========================================================================
    py::class_<cfm64::SplitMix64>(m, "SplitMix64",
        "Fast PRNG based on SplitMix64 algorithm")
        .def(py::init<uint64_t>(), py::arg("seed"))
        .def("next", &cfm64::SplitMix64::next, "Generate next random number")
        .def_static("hash", &cfm64::SplitMix64::hash,
            py::arg("key"), py::arg("data"),
            "Stateless hash function")
        .def_static("derive_key", &cfm64::SplitMix64::derive_key,
            py::arg("base_key"), py::arg("data"),
            "Derive a new key from base key and data");

    // ========================================================================
    // FeistelPermutation — Core permutation
    // ========================================================================
    py::class_<cfm64::FeistelPermutation>(m, "FeistelPermutation",
        R"doc(
Feistel Network Permutation.

Provides bijective (1-to-1) mapping over arbitrary domain sizes.
O(1) memory, O(1) per-index computation.

Args:
    seed: Permutation key
    domain_size: Size of the permutation domain
    rounds: Number of Feistel rounds (default 4)
)doc")
        .def(py::init<uint64_t, size_t, size_t>(),
            py::arg("seed"),
            py::arg("domain_size"),
            py::arg("rounds") = 4)
        .def("permute", &cfm64::FeistelPermutation::permute, py::arg("index"))
        .def("permute_batch", [](const cfm64::FeistelPermutation& self, py::array_t<size_t> indices) {
            auto buf = indices.unchecked<1>();
            const py::ssize_t n = buf.shape(0);
            auto result = py::array_t<size_t>(n);
            auto res_buf = result.mutable_unchecked<1>();
            const size_t* in_ptr = buf.data(0);
            size_t* out_ptr = res_buf.mutable_data(0);
            {
                py::gil_scoped_release release;
                for (py::ssize_t i = 0; i < n; ++i) {
                    out_ptr[i] = self.permute(in_ptr[i]);
                }
            }
            return result;
        }, py::arg("indices"))
        .def("permute_range", [](const cfm64::FeistelPermutation& self, size_t count, size_t start) {
            auto result = py::array_t<size_t>(static_cast<py::ssize_t>(count));
            size_t* out_ptr = result.mutable_unchecked<1>().mutable_data(0);
            {
                py::gil_scoped_release release;
                constexpr size_t kParallelThreshold = 16384;
                if (count >= kParallelThreshold) {
                    PersistentThreadPool::instance().parallel_for(count, [&](size_t lo, size_t hi) {
                        for (size_t i = lo; i < hi; ++i) {
                            out_ptr[i] = self.permute(start + i);
                        }
                    });
                } else {
                    for (size_t i = 0; i < count; ++i) {
                        out_ptr[i] = self.permute(start + i);
                    }
                }
            }
            return result;
        }, py::arg("count"), py::arg("start") = 0)
        .def("permute_range_u32", [](const cfm64::FeistelPermutation& self, size_t count, size_t start) {
            auto result = py::array_t<uint32_t>(static_cast<py::ssize_t>(count));
            uint32_t* out_ptr = result.mutable_unchecked<1>().mutable_data(0);
            {
                py::gil_scoped_release release;
                constexpr size_t kParallelThreshold = 16384;
                if (count >= kParallelThreshold) {
                    PersistentThreadPool::instance().parallel_for(count, [&](size_t lo, size_t hi) {
                        for (size_t i = lo; i < hi; ++i) {
                            out_ptr[i] = static_cast<uint32_t>(self.permute(start + i));
                        }
                    });
                } else {
                    for (size_t i = 0; i < count; ++i) {
                        out_ptr[i] = static_cast<uint32_t>(self.permute(start + i));
                    }
                }
            }
            return result;
        }, py::arg("count"), py::arg("start") = 0)
        .def("permute_compute", [](const cfm64::FeistelPermutation& self, size_t count, size_t start) {
            uint64_t total = 0;
            {
                py::gil_scoped_release release;
                constexpr size_t kParallelThreshold = 16384;
                if (count >= kParallelThreshold) {
                    const unsigned n_threads = PersistentThreadPool::instance().total_threads();
                    std::vector<uint64_t> partials(n_threads, 0);
                    const size_t chunk = (count + n_threads - 1) / n_threads;
                    PersistentThreadPool::instance().parallel_for(count, [&](size_t lo, size_t hi) {
                        const unsigned tid = static_cast<unsigned>(lo / chunk);
                        uint64_t acc = 0;
                        for (size_t i = lo; i < hi; ++i) {
                            acc ^= self.permute(start + i);
                        }
                        partials[tid] = acc;
                    });
                    for (uint64_t p : partials) {
                        total ^= p;
                    }
                } else {
                    for (size_t i = 0; i < count; ++i) {
                        total ^= self.permute(start + i);
                    }
                }
            }
            return total;
        }, py::arg("count"), py::arg("start") = 0)
        .def("inverse_permute", &cfm64::FeistelPermutation::inverse_permute, py::arg("index"))
        .def("size", &cfm64::FeistelPermutation::size)
        .def("key", &cfm64::FeistelPermutation::key)
        .def("state_bytes", &cfm64::FeistelPermutation::state_bytes)
        .def("__len__", &cfm64::FeistelPermutation::size)
        .def("__getitem__", &cfm64::FeistelPermutation::permute);

    // ========================================================================
    // BlockShuffle — Two-level shuffler
    // ========================================================================
    py::class_<cfm64::BlockShuffle>(m, "BlockShuffle",
        R"doc(
I/O-Aware Block Shuffler.

Level 1: Shuffles which BLOCKS to load from disk (sequential I/O).
Level 2: Shuffles items AFTER block is loaded into RAM.

Args:
    dataset_size: Total number of samples
    block_size: Samples per block
    seed: Epoch seed
    rounds: Feistel rounds (default 4)
)doc")
        .def(py::init<size_t, size_t, uint64_t, size_t>(),
            py::arg("dataset_size"),
            py::arg("block_size"),
            py::arg("seed"),
            py::arg("rounds") = 4)
        // Level 1
        .def("get_block_to_load", &cfm64::BlockShuffle::get_block_to_load, py::arg("position"))
        .def("get_block_order", &cfm64::BlockShuffle::get_block_order)
        .def("get_block_size", &cfm64::BlockShuffle::get_block_size, py::arg("block_id"))
        .def("get_block_start", &cfm64::BlockShuffle::get_block_start, py::arg("block_id"))
        // Level 2
        .def("get_intra_block_order", &cfm64::BlockShuffle::get_intra_block_order, py::arg("block_id"))
        .def("get_item_offset", &cfm64::BlockShuffle::get_item_offset,
            py::arg("block_id"), py::arg("position"))
        .def("expected_locality_factor", &cfm64::BlockShuffle::expected_locality_factor)
        // Accessors
        .def("dataset_size", &cfm64::BlockShuffle::dataset_size)
        .def("block_size", &cfm64::BlockShuffle::block_size)
        .def("num_blocks", &cfm64::BlockShuffle::num_blocks)
        .def("seed", &cfm64::BlockShuffle::seed)
        .def("__len__", &cfm64::BlockShuffle::dataset_size);



}
