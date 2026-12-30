// Count nonlocal coincidences in the working CT frame. Units are voxels.
// Each raster start looks for a *different* surface sample at least 48
// pixels away in UV. The output encodes the smallest containing radius.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int pitch = 16;
int cell(double x) { return 1 + int(std::floor((x + 32) / pitch)); }
int64_t sq(int t) { return int64_t(t) * t; }
double distance2(const float *a, const float *b) {
    double z = double(a[0]) - b[0], y = double(a[1]) - b[1], x = double(a[2]) - b[2];
    return z * z + y * y + x * x;
}
} // namespace
extern "C" int near_sheet(int rows, int cols, const float *pos, const uint8_t *keep, uint8_t *out) {
    if (rows <= 0 || cols <= 0 || int64_t(rows) * cols > INT32_MAX)
        return -1;
    try {
        int n = rows * cols, dim[3] = {};
        for (int j = 0; j < n; ++j)
            if (keep[j]) {
                auto point = pos + 3 * size_t(j);
                for (int k = 0; k < 3; ++k) {
                    float v = point[k];
                    if (!(v >= -32 && v < 16384))
                        return -2;
                    dim[k] = std::max(dim[k], cell(v) + 2);
                }
            }
        size_t count = size_t(dim[0]) * dim[1] * dim[2];
        if (count > 300000000)
            return -3;
        auto key = [&](int z, int y, int x) { return (z * dim[1] + y) * dim[2] + x; };
        std::vector<int> head(count, -1), next(n);
        for (int j = 0; j < n; ++j)
            if (keep[j]) {
                auto a = pos + 3 * size_t(j);
                auto &v = head[key(cell(a[0]), cell(a[1]), cell(a[2]))];
                next[j] = v;
                v = j;
            }
#pragma omp parallel for schedule(dynamic, 2048)
        for (int i = 0; i < n; ++i)
            if (keep[i]) {
                auto a = pos + 3 * size_t(i);
                int r = i / cols, c = i % cols;
                double best = 101;
                // The entire closed radius-10 ball fits within these cell ranges.
                // Preserve the same comparisons as the double-precision KD tree.
                int z1 = cell(double(a[0]) + 10), y1 = cell(double(a[1]) + 10),
                    x1 = cell(double(a[2]) + 10);
                for (int z = cell(double(a[0]) - 10); z <= z1; z++)
                    for (int y = cell(double(a[1]) - 10); y <= y1; y++)
                        for (int x = cell(double(a[2]) - 10); x <= x1; x++)
                            for (int j = head[key(z, y, x)]; j >= 0; j = next[j]) {
                                if (sq(j / cols - r) + sq(j % cols - c) < 48 * 48)
                                    continue;
                                auto value = distance2(a, pos + 3 * size_t(j));
                                best = std::min(best, value);
                            }
                out[i] = best <= 25 ? 1 : best <= 36 ? 2 : best <= 100 ? 3 : 0;
            }
        return 0;
    } catch (...) {
        return -4;
    }
}

// Find observations outside the support of a fixed primary map. Coordinates
// are uint16 quarter voxels with the same half-voxel origin for both sets.
// Arrays belong to the Python index. Build once, query repeatedly per band.
namespace {
struct Coord {
    uint16_t z, y, x;
};
static_assert(sizeof(Coord) == 6);
constexpr int side = 64;
int64_t address(const Coord &a, int y, int x) {
    return (int64_t(a.z / side) * y + a.y / side) * x + a.x / side;
}
} // namespace
extern "C" int index_primary(const Coord *p, int n, int dz, int dy, int dx, int *head,
                             int *next) {
    for (int i = 0; i < n; ++i) {
        auto q = p[i];
        if (q.z / side >= dz || q.y / side >= dy || q.x / side >= dx)
            return -1;
        auto &first = head[address(q, dy, dx)];
        next[i] = first;
        first = i;
    }
    return 0;
}
extern "C" void uncovered(const Coord *p, int dz, int dy, int dx, const int *head,
                          const int *next, int n, const Coord *queries, int radius,
                          uint8_t *keep) {
#pragma omp parallel for schedule(dynamic, 4096)
    for (int i = 0; i < n; ++i) {
        auto q = queries[i];
        const int hiZ = std::min(dz - 1, (q.z + radius) / side),
                  hiY = std::min(dy - 1, (q.y + radius) / side),
                  hiX = std::min(dx - 1, (q.x + radius) / side);
        bool match = false;
        for (int z = std::max(0, (q.z - radius) / side); z <= hiZ && !match; ++z)
            for (int y = std::max(0, (q.y - radius) / side); y <= hiY && !match; ++y)
                for (int x = std::max(0, (q.x - radius) / side); x <= hiX && !match; ++x)
                    for (int j = head[(int64_t(z) * dy + y) * dx + x]; j >= 0; j = next[j]) {
                        auto a = p[j];
                        if (sq(q.z - a.z) + sq(q.y - a.y) + sq(q.x - a.x) <=
                            int64_t(radius) * radius) {
                            match = true;
                            break;
                        }
                    }
        keep[i] = !match;
    }
}

// Directed nearest neighbors within a closed radius of 6 scan voxels.
// Resolve equal distances by the lower input index, including duplicate points.
// Inputs use the original float coordinates, without quarter-voxel rounding.
extern "C" int nearest6(const float *refs, int nr, const float *queries, int nq, int *out) {
    if (nr < 0 || nq < 0)
        return -1;
    try {
        int dim[3] = {1, 1, 1};
        for (int i = 0; i < nr; ++i) {
            for (int k = 0; k < 3; ++k) {
                float v = refs[3 * size_t(i) + k];
                if (!(v >= -32 && v < 16384))
                    return -2;
                dim[k] = std::max(dim[k], cell(v) + 1);
            }
        }
        size_t count = size_t(dim[0]) * dim[1] * dim[2];
        if (count > 300000000)
            return -3;
        auto at = [&](int z, int y, int x) { return (z * dim[1] + y) * dim[2] + x; };
        std::vector<int> head(count, -1), next(nr);
        for (int i = 0; i < nr; ++i) {
            auto a = refs + 3 * size_t(i);
            auto &top = head[at(cell(a[0]), cell(a[1]), cell(a[2]))];
            next[i] = top;
            top = i;
        }
        int invalid = 0;
#pragma omp parallel for schedule(dynamic, 4096) reduction(|:invalid)
        for (int i = 0; i < nq; ++i) {
            auto a = queries + 3 * size_t(i);
            int lo[3], hi[3];
            bool valid = true;
            for (int k = 0; k < 3; ++k) {
                if (!(a[k] >= -32 && a[k] < 16384)) {
                    valid = false;
                    break;
                }
                lo[k] = std::max(0, cell(double(a[k]) - 6));
                hi[k] = std::min(dim[k] - 1, cell(double(a[k]) + 6));
            }
            if (!valid) {
                invalid = 1;
                continue;
            }
            double best = 36;
            int id = -1;
            for (int z = lo[0]; z <= hi[0]; ++z)
                for (int y = lo[1]; y <= hi[1]; ++y)
                    for (int x = lo[2]; x <= hi[2]; ++x)
                        for (int j = head[at(z,y,x)]; j >= 0; j = next[j]) {
                            double d = distance2(a, refs + 3 * size_t(j));
                            if (d < best || (d == best && (id < 0 || j < id))) {
                                best = d;
                                id = j;
                            }
                        }
            out[i] = id;
        }
        return invalid ? -2 : 0;
    } catch (...) {
        return -4;
    }
}

// Populate per-vertex scale errors and continuity for matched-support tests.
// Index is a prefix sum over the mask, so observed vertices are numbered from one.
extern "C" int sheet_runs(int h, int w, const float *p, const uint8_t *mask,
                           const int *index, int measured, double *ratios, uint8_t *runs) {
    if (h <= 0 || w <= 0 || int64_t(h) * w > INT32_MAX)
        return -1;
    int count = 0;
    for (int i = 0; i < h*w; ++i)
        if (mask[i] && index[i] != ++count)
            return -2;
    if (measured != count)
        return -3;
    for (int axis = 0; axis < 2; ++axis) {
        const int lines = axis ? h : w, width = axis ? w : h, step = axis ? 1 : w;
#pragma omp parallel for schedule(static)
        for (int row = 0; row < lines; ++row) {
            double length[12] = {};
            int live = 0, first = axis ? row*w : row;
            for (int j = 1; j < width; ++j) {
                int i = first + j*step;
                if (!mask[i] || !mask[i-step]) {
                    live = 0;
                    continue;
                }
                auto a = p + size_t(i)*3;
                const auto b = a - 3*size_t(step);
                const float z = a[0]-b[0], y = a[1]-b[1], x = a[2]-b[2];
                float d = std::sqrt(z*z + y*y + x*x);
                if (!(d > 4 && d < 16)) {
                    live = 0;
                    continue;
                }
                length[j%12] = d;
                ++live;
                if (live >= 12) {
                    double total = 0;
                    for (double t: length) total += t;
                    int64_t offset = index[i-6*step] - 1;
                    ratios[2*offset + axis] = std::max(total / 96, 96 / total);
                }
                if (live >= 48) {
                    int64_t offset = index[i-24*step] - 1;
                    runs[2*offset + axis] = 1;
                }
            }
        }
    }
    return 0;
}
