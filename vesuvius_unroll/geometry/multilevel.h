// Hierarchical initialization for the unrestricted integer L1 winding solve.
// Include after Solver. Every final cut runs on the complete original slab.
#include <functional>
#include <limits>
#include <queue>
#include <utility>
namespace {
struct Clusters {
    std::vector<int> parent;
    explicit Clusters(int n) : parent(n, -1) {}
    int root(int v) {
        if (parent[v] < 0)
            return v;
        return parent[v] = root(parent[v]);
    }
    void join(int i, int j, int limit = 16) {
        int a = root(i), b = root(j);
        if (a == b || -parent[a] - parent[b] > limit)
            return;
        if (parent[a] > parent[b])
            std::swap(a, b);
        parent[a] += parent[b];
        parent[b] = a;
    }
};

struct Reduction {
    int nodes;
    std::vector<int> index;
    std::vector<Edge> edges;
};

int32_t checked(Sum v) {
    if (v < INT32_MIN || v > INT32_MAX)
        throw std::runtime_error("turn overflow during contraction");
    return static_cast<int32_t>(v);
}

// Keep only links that are tight at the current seed when forming clusters.
// Turn differences within a cluster are preserved, not reset to zero.
// A node may nominate its strongest tight link if it carries enough of the
// total incident weight. The size cap limits the influence of a bad match.
Reduction reduce_graph(int n, int m, const Edge *edges, const int32_t *y) {
    std::vector<int> take(n, -1);
    std::vector<float> sum(n);
    for (int i = 0; i < m; i++) {
        const auto &e = edges[i];
        for (int j : {e.a, e.b}) {
            sum[j] += e.weight;
            if ((take[j] < 0 || e.weight > edges[take[j]].weight) && !error(e, y))
                take[j] = i;
        }
    }
    Clusters d(n);
    for (int i = 0; i < n; i++)
        if (take[i] >= 0) {
            const auto &e = edges[take[i]];
            if (e.weight >= sum[i] * .20)
                d.join(e.a, e.b);
        }
    int k = 0;
    std::fill(take.begin(), take.end(), -1);
    std::vector<int> idx(n);
    for (int i = 0; i < n; i++) {
        int v = d.root(i);
        if (take[v] < 0)
            take[v] = k++;
        idx[i] = take[v];
    }

    // The coarse unknown is an increment from the current labels. Combine
    // parallel links only if they demand the same signed increment.
    std::vector<int> head(k, -1), chain;
    std::vector<Edge> compact;
    compact.reserve(m / 2);
    chain.reserve(m / 2);
    for (int i = 0; i < m; i++) {
        const auto &e = edges[i];
        int a = idx[e.a], b = idx[e.b];
        if (a == b)
            continue;
        Sum off = -error(e, y);
        if (a > b) {
            std::swap(a, b);
            off = -off;
        }
        int tag = head[a];
        for (; tag >= 0; tag = chain[tag])
            if (compact[tag].b == b && compact[tag].k == off)
                break;
        if (tag >= 0) {
            compact[tag].weight += e.weight;
            continue;
        }
        chain.push_back(head[a]);
        head[a] = int(compact.size());
        compact.push_back({a, b, checked(off), e.weight});
    }
    return {k, std::move(idx), std::move(compact)};
}

// The last unrestricted cut has zero gain. Its residual graph identifies
// every other optimum of the same integer-weight objective. Write those
// labels as y + u. Loose links may tighten but cannot cross zero. On tight
// links, a residual arc a -> b requires u[a] <= u[b]. Opposite constraints
// force equality and usually collapse a whole connected component.
//
// Start with the bound u <= seed - y. Propagating the inequalities gives
// the greatest optimum no higher than the seed. One common upward shift
// gives the greatest optimum at the minimum number of upward unit steps.
// This restores the maximal-source tie convention even on disconnected
// islands, without assuming that optimal relative turns are unique.
void restore_order(Solver &solver, const int32_t *seed, int32_t *y) {
    const int n = solver.n, m = solver.m;
    Clusters d(n);
    auto arcs = solver.graph.get_first_arc();
    for (int i = 0; i < m; ++i) {
        const auto &e = solver.edges[i];
        if (error(e, y))
            continue;
        if (solver.arc[i] < 0)
            throw std::runtime_error("missing tight link");
        auto a = arcs + solver.arc[i];
        if (solver.graph.get_rcap(a) && solver.graph.get_rcap(a + 1))
            d.join(e.a, e.b, INT32_MAX);
    }
    std::vector<Sum> bound(n, std::numeric_limits<Sum>::max());
    for (int i = 0; i < n; ++i) {
        auto &v = bound[d.root(i)];
        v = std::min(v, Sum(seed[i]) - y[i]);
    }
    struct Link {
        Sum cost;
        int target, next;
    };
    std::vector<Link> links;
    std::vector<int> head(n, -1);
    auto add = [&](int a, int b, Sum cost) {
        links.push_back({cost, b, head[a]});
        head[a] = int(links.size()) - 1;
    };
    for (int i = 0; i < m; ++i) {
        const auto &e = solver.edges[i];
        int a = d.root(e.a), b = d.root(e.b);
        if (a == b)
            continue;
        Sum v = error(e, y);
        if (v > 0)
            add(b, a, v);
        else if (v < 0)
            add(a, b, -v);
        else {
            auto arc = arcs + solver.arc[i];
            if (solver.graph.get_rcap(arc))
                add(b, a, 0);
            if (solver.graph.get_rcap(arc + 1))
                add(a, b, 0);
        }
    }
    using Item = std::pair<Sum, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> todo;
    if (!links.empty())
        for (int i = 0; i < n; ++i)
            if (head[i] >= 0)
                todo.emplace(bound[i], i);
    while (!todo.empty()) {
        auto [v, a] = todo.top();
        todo.pop();
        if (v != bound[a])
            continue;
        for (int j = head[a]; j >= 0; j = links[j].next) {
            const auto &e = links[j];
            if (v + e.cost < bound[e.target]) {
                bound[e.target] = v + e.cost;
                todo.emplace(bound[e.target], e.target);
            }
        }
    }
    Sum shift = 0;
    for (int i = 0; i < n; i++)
        shift = std::max(shift, Sum(seed[i]) - y[i] - bound[d.root(i)]);
    for (int i = 0; i < n; i++)
        y[i] = checked(y[i] + bound[d.root(i)] + shift);
}

int coarse_solve(int n, int m, const Edge *edges, int32_t *y, int depth, int limit, Sum *trace,
                 const int32_t *seed) {
    if (depth < 5 && n > 10000) {
        auto g = reduce_graph(n, m, edges, y);
        if (g.nodes < n * .92 && !g.edges.empty()) {
            std::vector<int32_t> delta(g.nodes, 0);
            coarse_solve(g.nodes, int(g.edges.size()), g.edges.data(), delta.data(),
                         depth + 1, limit, trace, seed);
            for (int i = 0; i < n; i++)
                y[i] = checked(Sum(y[i]) + delta[g.index[i]]);
            // After a reduction, solve only every fourth level on the
            // way back up. Depth zero always makes an unrestricted cut.
            if (depth % 4)
                return 0;
        }
    }
    Solver solver(n, m, edges, y);
    std::vector<uint8_t> up(n);
    int k = 0;
    while (k < limit) {
        const Sum gain = solver.step(y, up.data());
        if (!gain)
            break;
        trace[k++] = gain;
        std::copy(solver.expected.begin(), solver.expected.end(), y);
    }
    if (depth == 0) {
        if (k == limit)
            throw std::runtime_error("unrestricted solver reached cut limit");
        restore_order(solver, seed, y);
    }
    return k;
}
} // namespace

extern "C" int winding_coarse(int n, int m, const Edge *edges, int32_t *y, int limit,
                              Sum *trace, char *message, size_t size) {
    try {
        double initial = 0, final = 0;
        for (int i = 0; i < m; i++) {
            const auto &e = edges[i];
            if (e.a < 0 || e.a >= n || e.b < 0 || e.b >= n || e.a == e.b)
                throw std::runtime_error("invalid edge");
            if (!(e.weight > 0 && e.weight < 1000000))
                throw std::runtime_error("unsupported weight");
            initial += std::abs(error(e, y)) * double(e.weight);
        }
        if (initial == 0)
            return 0;
        if (limit <= 0)
            throw std::runtime_error("unrestricted solver reached cut limit");
        const std::vector<int32_t> seed(y, y + n);
        int k = coarse_solve(n, m, edges, y, 0, limit, trace, seed.data());
        for (int i = 0; i < m; i++)
            final += std::abs(error(edges[i], y)) * double(edges[i].weight);
        if (final > initial)
            throw std::runtime_error("coarse initialization increased original loss");
        return k;
    } catch (const std::exception &ex) {
        std::snprintf(message, size, "%s", ex.what());
        return -1;
    }
}
