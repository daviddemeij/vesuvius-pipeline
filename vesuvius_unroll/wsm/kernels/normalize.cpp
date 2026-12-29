// Compute a 256-entry z-score table per uint8 CT tile. The Python wrapper
// limits each row to 192^3 values, so n*sum2 and sum*sum fit in uint64.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" void wsm_tables(const std::uint8_t *input, std::size_t rows,
                           std::size_t width, float *table) {
    for (std::size_t row = 0; row < rows; ++row) {
        const auto *tile = input + row * width;
        auto *lut = table + row * 256;
        std::uint64_t n = 0, sum = 0, sum2 = 0;
        for (std::size_t i = 0; i < width; ++i) {
            const unsigned v = tile[i];
            n += (v != 0);
            sum += v;
            sum2 += v * v;
        }
        // Zero remains background. A constant nonzero tile maps to zero.
        if (n == 0) {
            std::fill_n(lut, 256, 0.0f);
            continue;
        }
        const double mean = double(sum) / n;
        const double var = double(n * sum2 - sum * sum) / double(n * n);
        const double scale = std::max(std::sqrt(var), 1e-6);
        lut[0] = 0.0f;
        for (int v = 1; v < 256; ++v)
            lut[v] = float((double(v) - mean) / scale);
    }
}

extern "C" void wsm_apply(const std::uint8_t *input, std::size_t rows,
                          std::size_t width, const float *table, float *out) {
    for (std::size_t row = 0; row < rows; ++row) {
        const float *lut = table + 256 * row;
        for (std::size_t i = row * width; i < (row + 1) * width; ++i)
            out[i] = lut[input[i]];
    }
}
