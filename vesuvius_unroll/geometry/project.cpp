// Projection of integer lattice centers. Keep the arithmetic order of
// export._project_numpy, including the batch-wide inverse stopping rule.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
struct Vertex {
    uint16_t zyx[3];
    int8_t normal[3], shift[2];
    uint8_t status, grade, strict_conflict;
};
static_assert(sizeof(Vertex) == 14 && offsetof(Vertex, shift) == 9 &&
              offsetof(Vertex, status) == 11);

struct UV {
    double x, y;
    UV operator+(UV q) const { return {x + q.x, y + q.y}; }
    UV operator-(UV q) const { return {x - q.x, y - q.y}; }
    UV operator*(double k) const { return {x * k, y * k}; }
};

UV shift(const Vertex& p) {
    return {p.shift[0] / 128., p.shift[1] / 128.};
}

// Sweep each block independently but converge across the original batch.
// Advance returns 0 for converged, 1 for another step, or 2 for NumPy fallback.
struct Block {
    int start;
    std::vector<int> active;
    std::vector<UV> src, dst;

    Block(int first, int n) : start(first), active(n), src(n), dst(n) {}

    int advance(int step, const Vertex* grid, int64_t width, const int64_t* x,
                const int64_t* y) {
        if (step) src.swap(dst);
        bool done = true;
        int left = 0;
        for (int k = 0; k < int(active.size()); ++k) {
            const int j = step ? active[k] : k;
            const UV target = {double(x[start + j]), double(y[start + j])};
            const UV a = step ? src[j] : target;
            const int64_t ix = int64_t(a.x), iy = int64_t(a.y);
            const double u = a.x - ix, v = a.y - iy;
            const Vertex* cell = grid + iy * width + ix;
            const UV p = shift(cell[0]), q = shift(cell[1]);
            const UV r = shift(cell[width]), s = shift(cell[width + 1]);
            // The first step starts at an integer center, so u = v = 0.
            const UV d = step ? (p * (1 - u) + q * u) * (1 - v) +
                                    (r * (1 - u) + s * u) * v
                              : p;
            const UV fixed = target - d, e = fixed - a;
            // A zero residual is a fixed point of both update rules. Only
            // these points can be retired early without changing the result.
            if (e.x == 0 && e.y == 0) {
                dst[j] = src[j] = a;
                continue;
            }
            active[left++] = j;
            if (std::abs(e.x) >= 1e-7 || std::abs(e.y) >= 1e-7) done = false;
            // A one-cell halo suffices while the inverse stays in this bound.
            if (std::abs(d.x) > .34 || std::abs(d.y) > .34) return 2;
            dst[j] = fixed;
            if (step >= 5) continue;
            const UV dx = step ? (q - p) * (1 - v) + (s - r) * v : q - p;
            const UV dy = step ? (r - p) * (1 - u) + (s - q) * u : r - p;
            const double xx = 1 + dx.x, yy = 1 + dy.y;
            const double det = xx * yy - dy.x * dx.y;
            if (det == 0) return 2;
            const UV next = {a.x + (yy * e.x - dy.x * e.y) / det,
                             a.y + (xx * e.y - dx.y * e.x) / det};
            if (std::abs(next.x - target.x) <= .34 &&
                std::abs(next.y - target.y) <= .34)
                dst[j] = next;
        }
        active.resize(left);
        return done ? 0 : 1;
    }
};

void sample(const Vertex* grid, int64_t width, UV a, float* pos, float* norm) {
    const int64_t ix = int64_t(a.x), iy = int64_t(a.y);
    const double u = a.x - ix, v = a.y - iy;
    const auto center = int64_t(a.y + .5) * width + int64_t(a.x + .5);
    const auto& ref = grid[center];
    const double weights[] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
    double xyz[3] = {}, normal[3] = {}, total = 0;
    for (int i = 0; i < 4; ++i) {
        const auto k = (iy + i / 2) * width + ix + i % 2;
        const auto& b = grid[k];
        const double w = weights[i];
        if (!b.status || w == 0) continue;
        int dot = 0;
        double d2 = 0;
        for (int c = 0; c < 3; ++c) {
            const double d = (int(b.zyx[c]) - int(ref.zyx[c])) * .25;
            d2 += d * d;
            dot += b.normal[c] * ref.normal[c];
        }
        const auto gap = std::abs(k - center);
        if (dot < 0 || d2 > ((gap == 1 || gap == width) ? 324 : 648)) continue;
        total += w;
        for (int c = 0; c < 3; ++c) {
            xyz[c] += w * (b.zyx[c] * .25 + .5);
            normal[c] += w * (b.normal[c] / 127.);
        }
    }
    const double length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                                    normal[2] * normal[2]);
    const bool ok = ref.status && total >= .499 && length >= .65 * total;
    const float missing = std::numeric_limits<float>::quiet_NaN();
    for (int c = 0; c < 3; ++c) {
        pos[c] = ok ? float(xyz[c] / total) : missing;
        norm[c] = ok ? float(normal[c] / length) : missing;
    }
}
} // namespace

extern "C" int project_centers(const Vertex* grid, int64_t height, int64_t width,
                               int n, const int64_t* x, const int64_t* y,
                               float* pos, float* norm) try {
    for (int j = 0; j < n; ++j)
        if (x[j] < 1 || x[j] >= width - 1 || y[j] < 1 || y[j] >= height - 1)
            return 0;
    constexpr int batch = 8192;
    const int count = 1 + (n - 1) / batch;
#ifdef _OPENMP
    const int workers = std::min({count, omp_get_max_threads(), 8});
#endif
    std::vector<Block> blocks;
    blocks.reserve(count);
    for (int i = 0; i < count; ++i)
        blocks.emplace_back(i * batch, std::min(n - i * batch, batch));
    for (int step = 0; step < 256; ++step) {
        int state = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1) reduction(|:state)
#endif
        for (int i = 0; i < count; ++i)
            state |= blocks[i].advance(step, grid, width, x, y);
        if (state >= 2) return 0;
        if (state) continue;
        // The reference interpolates at the start of the converged step.
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) if(workers > 1)
#endif
        for (int i = 0; i < count; ++i) {
            const Block& b = blocks[i];
            for (int j = 0; j < int(b.src.size()); ++j) {
                const int64_t at = 3LL * (b.start + j);
                sample(grid, width, b.src[j], pos + at, norm + at);
            }
        }
        return 1;
    }
    return 0;
} catch (...) {
    return 0;
}
