// Dynamic unit cuts with the outside node (id zero) fixed on each side.
// Both networks see the winning step. In the losing network a removed edge
// can still have residual capacity, which must be moved to the terminals.
#include <algorithm>
#include <cmath>
#include <future>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <bk/graph.h>

namespace {
using Sum = int64_t;
using Cap = int32_t;
using Graph = bk::Graph<Cap,Cap,Sum>;
struct Edge { int32_t a,b,k; float weight; };
static_assert(sizeof(Edge)==16);
void fail(const char *s) { throw std::runtime_error(s); }
Sum error(const Edge &e, const int32_t *y) {
    return Sum(y[e.b])-y[e.a]-e.k;
}

void adjust(Graph &g, int i, Sum amount, bool reuse) {
    if (!amount) return;
    Sum cap = g.get_trcap(i) + amount;
    if (std::abs(cap)>INT32_MAX) fail("terminal overflow");
    g.set_trcap(i, Cap(cap));
    if (reuse) g.mark_node(i);
}

struct Outside {
    const int n, m;
    const Edge *const edges;
    Graph low, high;
    std::vector<Cap> w;
    std::vector<int> arc;
    std::vector<int32_t> previous, expected;
    Sum offset = 0;

    Outside(int n, int m, const Edge *edges)
        : n(n), m(m), edges(edges), low(n,m,fail), high(n,m,fail), w(m), arc(m,-1) {
        low.add_node(n);
        high.add_node(n);
        for (int i=0;i<m;++i) {
            const auto &e=edges[i];
            if (e.a<0 || e.a>=n || e.b<0 || e.b>=n || e.a==e.b)
                fail("invalid edge");
            if (!(e.weight>0 && e.weight<1000000)) fail("unsupported weight");
            w[i]=std::max(1L,std::lrint(1024.*e.weight));
        }
    }

    void update(const int32_t *y, bool reuse) {
        if (reuse && !std::equal(expected.begin(),expected.end(),y))
            fail("expected the preceding cut's exact move");
        for (int i=0;i<m;++i) {
            const auto &e=edges[i];
            const Sum d=error(e,y), old=reuse ? error(e,previous.data()) : 0;
            if (reuse && ((d==0)==(old==0))) continue;
            const Cap v=w[i];
            if (!e.a || !e.b) {
                // Orient from outside to the free endpoint. At outside=0,
                // the cost of raising this endpoint is +/-v. At outside=1
                // the constant is the cost of moving only the outside.
                const int j=e.a ? e.a : e.b;
                const Sum q=e.a ? -d : d, prior=e.a ? -old : old;
                const Sum a=(q<0 ? v : -v) - (reuse ? (prior<0 ? v : -v) : 0);
                const Sum b=(q>0 ? -v : v) - (reuse ? (prior>0 ? -v : v) : 0);
                adjust(low,j,a,reuse);
                adjust(high,j,b,reuse);
                offset+=b;
                continue;
            }
            if (!reuse && d) {
                const Cap t=d>0 ? v : -v;
                for (auto g : {&low,&high}) {
                    adjust(*g,e.a,t,false);
                    adjust(*g,e.b,-t,false);
                }
                continue;
            }
            const Cap ab=!d ? (!reuse ? v : old>0 ? 2*v : 0) : 0;
            const Cap ba=!d ? (!reuse ? v : old<0 ? 2*v : 0) : 0;
            if (arc[i]<0) {
                if (d) fail("missing tight edge");
                arc[i]=low.get_arc_num();
                low.add_edge(e.a,e.b,ab,ba);
                high.add_edge(e.a,e.b,ab,ba);
            } else {
                for (auto g : {&low,&high}) {
                    auto a=g->get_first_arc()+arc[i];
                    if (d) {
                        // Removing the tight term replaces its current flow
                        // f by +/-v. Residuals are (v-f,v+f), so the missing
                        // slope is exactly one signed reverse or forward arc.
                        const Sum t=d>0 ? g->get_rcap(a+1) : -g->get_rcap(a);
                        adjust(*g,e.a,t,false);
                        adjust(*g,e.b,-t,false);
                    }
                    g->set_rcap(a,ab);
                    g->set_rcap(a+1,ba);
                }
            }
            if (reuse) for (auto g : {&low,&high}) {
                g->mark_node(e.a);
                g->mark_node(e.b);
            }
        }
    }

    Sum step(const int32_t *y,uint8_t *up) {
        bool reuse=!previous.empty();
        update(y,reuse);
        // Each side has its own residual network. Finish both before
        // reading a mask or updating any capacity for the next move.
        auto other=std::async(std::launch::async,[this,reuse]{ low.maxflow(reuse); });
        high.maxflow(reuse);
        other.get();
        Sum left=0,right=-offset;
        for (int j=1;j<n;++j) {
            left+=std::max(0,low.get_trcap(j));
            right+=std::max(0,high.get_trcap(j));
        }
        if (left<0 || right<0) fail("invalid conditioned gain");
        up[0]=right>=left;
        Graph &g=up[0] ? high : low;
        for (int j=1;j<n;++j) up[j]=g.what_segment(j,bk::SOURCE)==bk::SOURCE;
        Sum measured=0;
        for (int i=0;i<m;++i) {
            const auto &e=edges[i];
            const int delta=int(up[e.b])-up[e.a];
            if (!delta) continue;
            const Sum d=error(e,y);
            measured+=w[i]*(std::abs(d)-std::abs(d+delta));
        }
        if (measured!=std::max(left,right)) fail("conditioned gain mismatch");
        previous.assign(y,y+n);
        expected=previous;
        if (measured) for (int j=0;j<n;++j) {
            if (up[j] && y[j]==INT32_MAX) fail("turn overflow");
            expected[j]+=up[j];
        }
        return measured;
    }
};
}

extern "C" void drop_cut(Outside *p) { delete p; }
extern "C" int64_t winding_step(Outside **state, int n, int m, const Edge *edges,
                                const int32_t *y, uint8_t *up, char *message, size_t size) {
    try {
        if (!*state) *state = new Outside(n,m,edges);
        return (*state)->step(y,up);
    } catch (const std::exception &ex) {
        std::snprintf(message,size,"%s",ex.what());
        return -1;
    }
}
