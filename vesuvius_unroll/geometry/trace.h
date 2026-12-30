// Trace competing WSM observations from unambiguous sheet boundaries.
// Pixel positions are in graph cells (two scan voxels). The cost below
// measures departures from a single raster step in scan coordinates.
#include <atomic>

namespace {
V pixel_normal(const Pixel &a) { return V{float(a.nz), float(a.ny), float(a.nx)}.unit(); }

constexpr float blocked = 1e5f;
float trace_cost(const Pixel &a, const Pixel &b, bool diagonal, bool strict) {
    V v = (a.p - b.p) * 2.f;
    const V u = pixel_normal(a), n = pixel_normal(b);
    float c = u.dot(n);
    const float target = diagonal ? 11.314f : 8.f;
    float gap = max(fabsf(u.dot(v)), fabsf(n.dot(v)));
    float e = fabsf(v.length() - target);
    if (strict) {
        if (e > .34f * target || gap > .38f * target || c < .74f)
            return blocked;
    } else if (e > .46f * target || gap > .58f * target || c < .48f)
        return blocked;
    return (1.f + .42f * e + .45f * gap + 3.f * (1.f - c)) * (target / 8.f);
}

bool supported(const Pixel &p, int nz, int ny, int nx) {
    V q = p.p * 2.f;
    return p.w >= .08f && q.z >= .5f && q.z < nz - 1.5f && q.y >= .5f && q.y < ny - 1.5f &&
           q.x >= .5f && q.x < nx - 1.5f;
}
} // namespace

// Before this call each disputed pixel has up to four independent WSM
// candidates. There are no synthetic candidates. Slots map raster cells to
// candidate groups. The reverse order is fixed for reproducible tie breaks.
extern "C" int trace_sheet(int h, int w, const Pixel *image, const uint8_t *observed,
                           const uint8_t *edge, int n, const Pixel *input, const int *slots,
                           const int *cells, int8_t *pick, int nz, int ny, int nx) {
    if (h <= 0 || w <= 2 || size_t(h) * w > 224000000 || n < 0 || n > h * w)
        return -1;
    try {
        constexpr int reach = 160;
        constexpr float margin = .16f;
        using Pair = pair<float, int>;
        // Every admissible step costs at least one, so a cost in [k,k+1)
        // can only improve a later bucket. Bucket indices schedule work.
        // The distances and runner-up comparisons retain full precision.
        // Bound the schedule even for a tall narrow raster.
        const int rows = max(8, (h + 4095) / 4096);
        const int strips = (h + rows - 1) / rows;
        vector<vector<Pair>> queue(size_t(strips) * reach);
        std::atomic<bool> failed(false);
        for (int i = 0; i < n; ++i)
            if (cells[i] < 0 || cells[i] >= h * w || slots[cells[i]] != i ||
                (i && cells[i] <= cells[i - 1]))
                return -1;
        for (int i = 0; i < h * w; i++) {
            int a = slots[i];
            if (a >= 0 && (a >= n || cells[a] != i))
                return -1;
        }
        vector<float> cost(4 * n, 1e6f);
        vector<uint8_t> anchor(4 * n);
        fill(pick, pick + n, -1);
        auto update = [&](int a, float next) {
            if (next < reach && next < cost[a]) {
                cost[a] = next;
                try {
                    queue[int(next) * strips + cells[a / 4] / w / rows].emplace_back(next, a);
                } catch (const std::bad_alloc &) {
                    failed = true;
                }
            }
        };
        const int step[] = {1, -1, w, -w, w + 1, w - 1, -w + 1, -w - 1};
        // Only start paths with two independent neighbors on the existing sheet.
        // A halo-only sample may veto a jump but cannot establish a starting point.
        vector<int> first(strips + 1);
        for (int s = 1; s < strips; ++s)
            first[s] = int(lower_bound(cells, cells + n, s * rows * w) - cells);
        first[strips] = n;
#pragma omp parallel for schedule(dynamic, 1) if (n >= 50000)
        for (int s = 0; s < strips; ++s) {
            for (int i = first[s]; i < first[s + 1]; i++) {
                int cell = cells[i];
                for (int m = 0; m < 4; ++m) {
                    int a = i * 4 + m;
                    const Pixel &p = input[a];
                    if (!supported(p, nz, ny, nx))
                        continue;
                    float s = 0;
                    int good = 0, bad = 0;
                    for (int t : step) {
                        int j = cell + t;
                        if (j < 0 || j >= h * w || abs(j % w - cell % w) > 1 || !observed[j])
                            continue;
                        bool diagonal = abs(t) != 1 && abs(t) != w;
                        float f = trace_cost(p, image[j], diagonal, true);
                        if (f < blocked && !edge[j]) {
                            s += f;
                            ++good;
                        }
                        if (!diagonal && f >= blocked &&
                            trace_cost(p, image[j], false, false) >= blocked)
                            bad++;
                    }
                    if (!bad && good >= 2) {
                        update(a, s / good + 1.f / good);
                        anchor[a] = 1;
                    }
                }
            }
        }
        // Multi-source shortest paths. Keep hypotheses separate until after
        // propagation. A second plausible sheet can still veto the assignment.
        // A strip can write to itself or either adjacent strip. With
        // three colors all writes in a parallel pass are disjoint, even
        // when they enqueue candidates on the neighboring rows.
#pragma omp parallel if (n >= 50000)
        {
            for (int level = 0; level < reach; ++level)
                for (int color = 0; color < 3; ++color) {
#pragma omp for schedule(dynamic, 1)
                    for (int s = color; s < strips; s += 3) {
                        auto &pending = queue[level * strips + s];
                        for (auto [c, a] : pending) {
                            if (cost[a] != c)
                                continue;
                            int p = cells[a / 4];
                            for (int t : step) {
                                int j = p + t;
                                if (j < 0 || j >= h * w || abs(j % w - p % w) > 1)
                                    continue;
                                int slot = slots[j];
                                if (slot < 0)
                                    continue;
                                bool diagonal = abs(t) != 1 && abs(t) != w;
                                for (int b = slot * 4; b < slot * 4 + 4; ++b) {
                                    if (c + 1 >= cost[b] || !supported(input[b], nz, ny, nx))
                                        continue;
                                    const auto &x = input[b];
                                    float f = trace_cost(input[a], x, diagonal, true);
                                    if (f < blocked)
                                        update(b, c + max(1.f, f) + .15f / max(.25f, x.w));
                                }
                            }
                        }
                        vector<Pair>().swap(pending);
                    }
                }
        }
        if (failed)
            return -1;
#pragma omp parallel for schedule(static) if (n >= 50000)
        for (int i = 0; i < n; i++) {
            int a = int(min_element(cost.begin() + 4 * i, cost.begin() + 4 * i + 4) - cost.begin());
            if (cost[a] >= blocked)
                continue;
            float next = blocked;
            for (int b = 4 * i; b < 4 * i + 4; b++)
                if (a != b)
                    next = min(next, cost[b]);
            if (next > cost[a] * (1 + margin) + 3 * margin)
                pick[i] = a % 4;
        }
        // Reject collisions simultaneously so traversal direction cannot choose
        // which side survives. Remove weakly connected tips in two more passes.
        for (int sweep = 0; sweep < 3; sweep++) {
            vector<uint8_t> drop(n);
#pragma omp parallel for schedule(dynamic, 4096) if (n >= 50000)
            for (int i = 0; i < n; ++i)
                if (pick[i] >= 0) {
                    const auto &x = input[4 * i + pick[i]];
                    int p = cells[i], near = 0, count = 0;
                    bool reject = false;
                    for (int t : step) {
                        int j = p + t;
                        if (j < 0 || j >= h * w || abs(j % w - p % w) > 1)
                            continue;
                        bool diagonal = abs(t) != 1 && abs(t) != w;
                        int a = slots[j];
                        if (!observed[j] && (a < 0 || pick[a] < 0))
                            continue;
                        const auto &y = observed[j] ? image[j] : input[4 * a + pick[a]];
                        if (trace_cost(x, y, diagonal, false) >= blocked) {
                            if (sweep == 0 && !diagonal)
                                reject = true;
                            continue;
                        }
                        ++count;
                        if (!diagonal)
                            ++near;
                    }
                    if (reject || near < 1 || count < 3)
                        drop[i] = 1;
                }
            for (int i = 0; i < n; ++i)
                if (drop[i])
                    pick[i] = -1;
        }
        // The best path might have passed through a candidate discarded above.
        // Only retain components still connected to a surviving original anchor.
        vector<uint8_t> keep(n);
        vector<int> connected;
        for (int i = 0; i < n; ++i)
            if (pick[i] >= 0 && anchor[4 * i + pick[i]]) {
                keep[i] = 1;
                connected.push_back(i);
            }
        for (size_t k = 0; k < connected.size(); ++k) {
            int i = connected[k], p = cells[i];
            for (int t : step) {
                int j = p + t;
                if (j < 0 || j >= h * w || abs(j % w - p % w) > 1)
                    continue;
                int a = slots[j];
                if (a < 0 || pick[a] < 0 || keep[a])
                    continue;
                bool diagonal = abs(t) != 1 && abs(t) != w;
                if (trace_cost(input[4 * i + pick[i]], input[4 * a + pick[a]], diagonal, true) <
                    blocked) {
                    keep[a] = 1;
                    connected.push_back(a);
                }
            }
        }
        for (int i = 0; i < n; ++i)
            if (!keep[i])
                pick[i] = -1;
        return int(connected.size());
    } catch (const std::exception &) {
        return -1;
    }
}
