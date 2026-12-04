/**
 * CFM64 — Celeres-Feistel Mix 64
 *
 * Feistel Network Implementation
 *
 * A balanced Feistel network that provides bijective (1-to-1) permutation
 * over arbitrary domain sizes using cycle-walking.
 *
 * Properties:
 * - Bijective: Every input maps to exactly one unique output
 * - Invertible: Can compute reverse permutation
 * - Stateless: Output depends only on (seed, index)
 * - O(1) memory: No arrays needed
 */

#ifndef CFM64_FEISTEL_HPP
#define CFM64_FEISTEL_HPP

#include <array>
#include <cstdint>
#include <cstddef>
#include <vector>
#include "splitmix64.hpp"

namespace cfm64 {

/**
 * Feistel Network Permutation
 *
 * Implements an unbalanced/balanced Feistel cipher structure for index permutation.
 * Uses cycle-walking to handle arbitrary domain sizes (not just powers of 2).
 */
class FeistelPermutation {
private:
    static constexpr size_t kMaxInlineRounds = 16;

    uint64_t key_;          // The permutation seed/key
    size_t domain_size_;    // N - total number of items
    size_t left_bits_;      // Bits for left half
    size_t right_bits_;     // Bits for right half
    uint64_t left_mask_;    // Mask for left half
    uint64_t right_mask_;   // Mask for right half
    size_t rounds_;         // Number of Feistel rounds
    std::array<uint64_t, kMaxInlineRounds> inline_keys_{};
    std::vector<uint64_t> extra_keys_;

    /**
     * Round function using SplitMix64
     */
    static uint64_t round_function(uint64_t round_key, uint64_t input) noexcept {
        return SplitMix64::hash(round_key, input);
    }

    const uint64_t* round_keys_ptr() const noexcept {
        return (rounds_ <= kMaxInlineRounds) ? inline_keys_.data() : extra_keys_.data();
    }

public:
    /**
     * Construct a Feistel permutation
     *
     * @param seed The permutation key (e.g., derived from epoch)
     * @param domain_size Total number of items (N)
     * @param rounds Number of Feistel rounds (default 4)
     */
    FeistelPermutation(uint64_t seed, size_t domain_size, size_t rounds = 4)
        : key_(seed)
        , domain_size_(domain_size)
        , left_bits_(0)
        , right_bits_(0)
        , left_mask_(0)
        , right_mask_(0)
        , rounds_(rounds)
    {
        // total_bits = ceil(log2(domain_size)), computed with integer ops.
        // std::log2 on a double loses precision near/above 2^53, which would
        // make total_bits one too small and silently break the bijection at
        // very large N (cycle-walking could never reach the high indices).
        // Integer bit-width is exact across the full 64-bit domain.
        size_t total_bits;
        if (domain_size <= 1) {
            total_bits = 1;
        } else {
            total_bits = 0;
            size_t v = domain_size - 1;
            while (v > 0) { ++total_bits; v >>= 1; }
            if (total_bits < 1) total_bits = 1;
        }
        // Split total_bits into left and right halves without rounding up to
        // an even bit-width, keeping the block domain at 2^total_bits (< 2x N).
        left_bits_ = total_bits / 2;
        right_bits_ = total_bits - left_bits_;
        left_mask_ = (1ULL << left_bits_) - 1;
        right_mask_ = (1ULL << right_bits_) - 1;

        if (rounds_ > kMaxInlineRounds) {
            extra_keys_.resize(rounds_);
        }
        uint64_t* keys = (rounds_ <= kMaxInlineRounds) ? inline_keys_.data() : extra_keys_.data();
        for (size_t r = 0; r < rounds_; ++r) {
            keys[r] = SplitMix64::hash(key_, r);
        }
    }

    /**
     * Permute a single index using the Feistel Network
     *
     * Uses cycle-walking to handle arbitrary N (not just powers of 2).
     * Guaranteed to return a unique value in [0, N-1] for each input in [0, N-1].
     *
     * @param index Input index in range [0, N-1]
     * @return Permuted index in range [0, N-1]
     */
    size_t permute(size_t index) const noexcept {
        if (domain_size_ <= 1) return 0;

        const uint64_t* keys = round_keys_ptr();
        size_t result = index;

        do {
            uint64_t left = result >> right_bits_;
            uint64_t right = result & right_mask_;

            for (size_t r = 0; r < rounds_; ++r) {
                if ((r & 1) == 0) {
                    left = (left ^ round_function(keys[r], right)) & left_mask_;
                } else {
                    right = (right ^ round_function(keys[r], left)) & right_mask_;
                }
            }

            result = (left << right_bits_) | right;

        } while (result >= domain_size_);

        return result;
    }

    /**
     * Inverse permutation
     *
     * Given a permuted index, recover the original index.
     * inverse_permute(permute(i)) == i for all i in [0, N-1]
     *
     * @param index Permuted index in range [0, N-1]
     * @return Original index in range [0, N-1]
     */
    size_t inverse_permute(size_t index) const noexcept {
        if (domain_size_ <= 1) return 0;

        const uint64_t* keys = round_keys_ptr();
        size_t result = index;

        do {
            uint64_t left = result >> right_bits_;
            uint64_t right = result & right_mask_;

            // Apply Feistel rounds in REVERSE order
            for (size_t r = rounds_; r > 0; --r) {
                size_t idx = r - 1;
                if ((idx & 1) == 0) {
                    left = (left ^ round_function(keys[idx], right)) & left_mask_;
                } else {
                    right = (right ^ round_function(keys[idx], left)) & right_mask_;
                }
            }

            result = (left << right_bits_) | right;

        } while (result >= domain_size_);

        return result;
    }

    // Accessors
    size_t size() const noexcept { return domain_size_; }
    uint64_t key() const noexcept { return key_; }
    size_t rounds() const noexcept { return rounds_; }
    size_t state_bytes() const noexcept {
        return sizeof(*this) + extra_keys_.capacity() * sizeof(uint64_t);
    }
};

} // namespace cfm64

#endif // CFM64_FEISTEL_HPP
