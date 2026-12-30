// Unit steps for sum(w * abs(turn[b] - turn[a] - k)) on a fixed graph.
// The BK library owns the residual network and both search trees.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <bk/graph.h>

namespace {
using Sum = int64_t;
using Cap = int32_t;
using Graph = bk::Graph<Cap, Cap, Sum>;
struct Edge { int32_t a, b, k; float weight; };
static_assert(sizeof(Edge) == 16);

Sum error(const Edge &e, const int32_t *y) {
    return Sum(y[e.b]) - y[e.a] - e.k;
}

void bk_error(const char *msg) {
    throw std::runtime_error(msg);  // override the library's exit(1) handler
}

struct Solver {
    const int n, m;
    const Edge *const edges;
    std::vector<Cap> w;
    std::vector<int> arc;
    struct Transition { int index; int old; };
    std::vector<Transition> changed;
    std::vector<int32_t> expected;
    Graph graph;

    Solver(int n, int m, const Edge *edges, const int32_t *y)
        : n(n), m(m), edges(edges), w(m), arc(m, -1), graph(n, m, bk_error) {
        std::vector<Sum> h(n, 0);
        for (int i = 0; i < m; ++i) {
            const auto &e = edges[i];
            if (e.a < 0 || e.a >= n || e.b < 0 || e.b >= n || e.a == e.b)
                throw std::invalid_argument("invalid edge");
            if (!(e.weight > 0 && e.weight < 1000000))
                throw std::invalid_argument("unsupported weight");
            // Same rounding as turns.cpp. Both residuals can grow to 2*w.
            w[i] = std::max(1L, std::lrint(1024. * e.weight));
            const Sum d = error(e, y);
            if (d == 0) continue;
            const Cap v = d > 0 ? w[i] : -w[i];
            h[e.a] -= v;
            h[e.b] += v;
        }
        graph.add_node(n);
        for (int j = 0; j < n; ++j) {
            if (std::abs(h[j]) > INT32_MAX)
                throw std::overflow_error("terminal exceeds 32 bits");
            graph.add_tweights(j, std::max<Sum>(0, -h[j]), std::max<Sum>(0, h[j]));
        }
        for (int i = 0; i < m; ++i) {
            const auto &e = edges[i];
            if (!error(e, y)) {
                arc[i] = graph.get_arc_num();
                graph.add_edge(e.a, e.b, w[i], w[i]);
            }
        }
    }

    void update(const int32_t *y) {
        if (!std::equal(expected.begin(), expected.end(), y))
            throw std::logic_error("expected the preceding cut's exact move");
        // The gain check already visited every crossing in graph order.
        // Only a transition between zero and ±1 changes the residuals.
        for (const auto [i, old] : changed) {
            const auto &e = edges[i];
            const Sum now = error(e, y);
            // A tight edge crossing the cut is saturated. Its signed flow
            // becomes the loose link's unary slope, leaving no residual arcs.
            // In the other direction, a newly tight edge inherits its old
            // slope as a feasible flow. Terminal imbalances stay unchanged.
            const Cap ab = !now && old > 0 ? 2*w[i] : 0;
            const Cap ba = !now && old < 0 ? 2*w[i] : 0;
            if (arc[i] < 0) {
                if (now) throw std::logic_error("missing residual arc");
                arc[i] = graph.get_arc_num();
                graph.add_edge(e.a, e.b, ab, ba);
            } else {
                auto a = graph.get_first_arc() + arc[i];
                if (now && graph.get_rcap(a + (now > 0)) != 0)
                    throw std::logic_error("unsaturated cut edge");
                graph.set_rcap(a, ab);
                graph.set_rcap(a + 1, ba);
            }
            graph.mark_node(e.a);
            graph.mark_node(e.b);
        }
    }

    Sum step(const int32_t *y, uint8_t *up) {
        const bool reuse = !expected.empty();
        if (reuse) update(y);
        graph.maxflow(reuse);
        // Direct capacity edits invalidate BK's cumulative flow counter.
        // Outstanding source demand bounds the gain of any unit move.
        Sum gain = 0;
        for (int j = 0; j < n; ++j) {
            up[j] = graph.what_segment(j, bk::SOURCE) == bk::SOURCE;
            gain += std::max(0, graph.get_trcap(j));
        }
        // Check the actual objective change against that bound on every
        // cut, including the final one and a truncated iteration budget.
        Sum measured = 0;
        changed.clear();
        for (int i = 0; i < m; ++i) {
            const auto &e = edges[i];
            const int delta = int(up[e.b]) - up[e.a];
            if (!delta) continue;
            const Sum d = error(e, y);
            measured += w[i] * (std::abs(d) - std::abs(d + delta));
            if (gain && (d == 0 || d + delta == 0))
                changed.push_back({i, int(d)});
        }
        if (measured != gain) throw std::logic_error("cut gain mismatch");
        expected.assign(y, y+n);
        if (gain) for (int j = 0; j < n; ++j) {
            if (up[j] && y[j] == INT32_MAX) throw std::overflow_error("turn overflow");
            expected[j] += up[j];
        }
        return gain;
    }
};
}

extern "C" void drop_cut(Solver *p) { delete p; }

// Build a spatially ordered snapshot after the deterministic forest seed.
// Morton order keeps nearby patches in nearby cache lines. A stable counting
// pass groups outgoing edges, preserving their order within each source.
// Inverse indices restore the original patch IDs on return.
extern "C" int winding_order(int n, int m, const float* zyx,
                             const int32_t* seed, const Edge* edges,
                             int32_t* y, Edge* graph, int32_t* inverse) {
    if (n <= 0 || m <= 0 || n >= (1 << 30) || m >= (1 << 30)) return -1;
    try {
        constexpr int mask = 1023;
        uint32_t spread[1024] = {};
        for (int i = 1; i <= mask; ++i)
            spread[i] = (spread[i >> 1] << 3) | unsigned(i & 1);
        std::vector<uint32_t> key(n);
        std::vector<int> order(n), tmp(n);
        for (int i = 0; i < n; ++i) {
            uint32_t v = 0;
            for (int dim = 0; dim < 3; ++dim) {
                float p = zyx[3 * size_t(i) + dim];
                if (!(p >= 0 && p < 16384)) return -2;
                v = (v << 1) | spread[int(p * (1.f / 16))];
            }
            key[i] = v;
            order[i] = i;
        }
        for (int shift = 0; shift < 30; shift += 10) {
            int offset[1025] = {};
            for (auto k : key) ++offset[1 + ((k >> shift) & mask)];
            for (int j = 1; j <= mask; ++j) offset[j] += offset[j-1];
            for (int i : order) tmp[offset[(key[i] >> shift) & mask]++] = i;
            order.swap(tmp);
        }
        for (int j = 0; j < n; ++j) {
            inverse[order[j]] = j;
            y[j] = seed[order[j]];
        }
        std::fill(tmp.begin(), tmp.end(), 0);
        for (int i = 0; i < m; ++i) {
            auto e = edges[i];
            if (e.a < 0 || e.a >= n || e.b < 0 || e.b >= n) return -3;
            ++tmp[e.a];
        }
        int start = 0;
        for (int id : order) {
            int size = tmp[id];
            tmp[id] = start;
            start += size;
        }
        for (int i = 0; i < m; ++i) {
            auto e = edges[i];
            graph[tmp[e.a]++] = {inverse[e.a], inverse[e.b], e.k, e.weight};
        }
        return 0;
    } catch (const std::exception&) {
        return -4;
    }
}

// Keep the entire descent inside a single call. The caller passes a private
// snapshot, so no Python callback can change the graph between unit cuts.
extern "C" int winding_descent(int n, int m, const Edge *edges, int32_t *y,
                               int limit, Sum *trace, char *message, size_t size) {
    try {
        Solver solver(n, m, edges, y);
        std::vector<uint8_t> up(n);
        int count = 0;
        while (count < limit) {
            const Sum gain = solver.step(y, up.data());
            if (!gain) break;
            trace[count++] = gain;
            std::copy(solver.expected.begin(), solver.expected.end(), y);
        }
        return count;
    } catch (const std::exception &ex) {
        std::snprintf(message, size, "%s", ex.what());
        return -1;
    }
}

extern "C" int64_t winding_step(Solver **state, int n, int m, const Edge *edges,
                                const int32_t *y, uint8_t *up, char *message, size_t size) {
    try {
        if (!*state) *state = new Solver(n, m, edges, y);
        return (*state)->step(y, up);
    } catch (const std::exception &ex) {
        std::snprintf(message, size, "%s", ex.what());
        return -1;
    }
}

#include "multilevel.h"
