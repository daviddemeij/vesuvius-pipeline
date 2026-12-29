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
    std::vector<int32_t> previous, expected;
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
        for (int i = 0; i < m; ++i) {
            const auto &e = edges[i];
            const Sum old = error(e, previous.data()), now = error(e, y);
            if ((old == 0) == (now == 0)) continue;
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
        const bool reuse = !previous.empty();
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
        for (int i = 0; i < m; ++i) {
            const auto &e = edges[i];
            const int delta = int(up[e.b]) - up[e.a];
            if (!delta) continue;
            const Sum d = error(e, y);
            measured += w[i] * (std::abs(d) - std::abs(d + delta));
        }
        if (measured != gain) throw std::logic_error("cut gain mismatch");
        previous.assign(y, y+n);
        expected = previous;
        if (gain) for (int j = 0; j < n; ++j) {
            if (up[j] && y[j] == INT32_MAX) throw std::overflow_error("turn overflow");
            expected[j] += up[j];
        }
        return gain;
    }
};
}

extern "C" void drop_cut(Solver *p) { delete p; }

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
