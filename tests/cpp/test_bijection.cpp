#include <cfm64/shuffle.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>

int main() {
    cfm64::BlockShuffle shuffle(6, 4, 42);
    std::array<int, 4> block{0, 1, 2, 3};
    try {
        shuffle.shuffle_block_inplace(0, block.data(), 2);
        return 1;
    } catch (const std::invalid_argument&) {
        if (block != std::array<int, 4>{0, 1, 2, 3}) return 2;
    }
    shuffle.shuffle_block_inplace(0, block.data(), block.size());
    std::sort(block.begin(), block.end());
    if (block != std::array<int, 4>{0, 1, 2, 3}) return 3;

    // The last block has two records, and the rest of the buffer belongs to its caller.
    shuffle.shuffle_block_inplace(1, block.data(), block.size());
    std::sort(block.begin(), block.begin() + 2);
    return block == std::array<int, 4>{0, 1, 2, 3} ? 0 : 4;
}
