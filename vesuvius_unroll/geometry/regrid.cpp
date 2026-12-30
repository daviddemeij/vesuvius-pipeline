#if defined(__AARCH64EL__) && defined(__ARM_NEON) && !defined(VESUVIUS_SCALAR)
#define VESUVIUS_REGRID_NEON
#include <arm_neon.h>
#endif
// Joint metric fit for the second flattening of an observed winding strip.
// Rest lengths use full-resolution 3D edges. Displacements are in map cells.
// Input volumes never enter the solve. No grade or turn assignments are edited.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>
using namespace std;
struct Vec {
    float x, y;
    Vec operator+(Vec r) const { return {x + r.x, y + r.y}; }
    Vec operator-(Vec r) const { return {x - r.x, y - r.y}; }
    Vec operator*(float f) const { return {x * f, y * f}; }
    float dot(Vec b) const { return x * b.x + y * b.y; }
    float det(Vec b) const { return x * b.y - y * b.x; }
    float length() const { return sqrtf(dot(*this)); }
};
struct Point {
    float z, y, x;
    Point operator+(Point r) const { return {z + r.z, y + r.y, x + r.x}; }
    Point operator-(Point r) const { return {z - r.z, y - r.y, x - r.x}; }
    Point operator*(float f) const { return {z * f, y * f, x * f}; }
    float dot(Point b) const { return z * b.z + y * b.y + x * b.x; }
    float norm2() const { return dot(*this); }
    Point cross(Point b) const {
        return {y * b.x - b.y * x, x * b.z - b.x * z, z * b.y - b.z * y};
    }
    float len() const { return sqrtf(dot(*this)); }
};
// Validate the observed triples directly. Boolean indexing would materialize
// more than a gigabyte of positions on each validation pass over PHerc0846B.
extern "C" int check_positions(int count, const Point *p, const uint8_t *mask) {
    int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
    for (int k = 0; k < count; ++k)
        if (mask[k]) {
            const auto v = p[k];
            // Strict comparisons also reject nonfinite values.
            bad |= !(abs(v.z) < 32768.f && abs(v.y) < 32768.f && abs(v.x) < 32768.f);
        }
    return bad;
}

// Test both triangulations so the result is independent of which corner
// is closest. Both opposite pairs of triangle normals must agree.
static bool oriented(Point a, Point b, Point c, Point d) {
    float ac = a.dot(c), bd = b.dot(d);
    return ac * bd > a.dot(d) * b.dot(c) && ac * bd > a.dot(b) * c.dot(d);
}
struct Rest {
    float ax, bx, by, w;
};
struct Edge {
    Vec u, v;
};
struct Grid {
    int h, w;
    vector<Rest> metric;
    vector<Vec> d;
    explicit Grid(int H, int W) : h(H), w(W), metric(h * w), d((h + 1) * (w + 1)) {}
};
// Average intrinsic lengths and shear over intact elementary quads. Partial
// blocks contribute only their valid quads. Elsewhere a weak grid prior extends
// the deformation across gaps without inventing a surface inside the gap.
static void build(Grid &g, const Point *p, const uint8_t *m, int h, int w, int step, float hole,
                  float aweight) {
#pragma omp parallel for schedule(static)
    for (int y = 0; y < g.h; y++)
        for (int x = 0; x < g.w; x++) {
            float su = 0, sv = 0, shear = 0, n = 0;
            for (int j = y * step; j < min((y + 1) * step, h - 1); j++)
                for (int i = x * step; i < min((x + 1) * step, w - 1); i++) {
                    int k = j * w + i;
                    if (!(m[k] && m[k + 1] && m[k + w] && m[k + w + 1]))
                        continue;
                    Point a = p[k + 1] - p[k], b = p[k + w] - p[k], c = p[k + w + 1] - p[k + w],
                          d = p[k + w + 1] - p[k + 1];
                    float la = a.len(), lb = b.len(), lc = c.len(), ld = d.len();
                    if (min(min(la, lb), min(lc, ld)) <= 4 || max(max(la, lb), max(lc, ld)) >= 16 ||
                        !oriented(a, b, c, d))
                        continue;
                    Point u = (a + c) * .5f, v = (b + d) * .5f;
                    float lu = u.len(), lv = v.len();
                    if (lu < 4 || lv < 4)
                        continue;
                    float corr = u.dot(v) / (lu * lv);
                    if (abs(corr) > .8f)
                        continue;
                    float s = 1.f / (1.f + .25f * ((la - lc) * (la - lc) + (lb - ld) * (lb - ld)));
                    su += s * (lu + aweight * (.5f * (la + lc) - lu));
                    sv += s * (lv + aweight * (.5f * (lb + ld) - lv));
                    shear += s * corr;
                    n += s;
                }
            float c = n ? shear / n : 0;
            float aug = n ? clamp(su / (8 * n), .60f, 1.52f) : 1.f;
            float avg = n ? clamp(sv / (8 * n), .60f, 1.52f) : 1.f;
            float v = n / (step * step), alpha = v / (v + hole);
            g.metric[y * g.w + x] = {1 + (aug - 1) * alpha, avg * c * alpha,
                                     1 + (avg * sqrtf(1 - c * c) - 1) * alpha, hole + v};
        }
}
static void shrink(const Grid &g, Grid &r) {
    for (int i = 0; i < r.h; i++)
        for (int j = 0; j < r.w; j++) {
            float a = 0, b = 0, c = 0, w = 0;
            for (int y = i * 2; y < min(g.h, i * 2 + 2); y++)
                for (int x = j * 2; x < min(g.w, j * 2 + 2); x++) {
                    Rest q = g.metric[y * g.w + x];
                    a += q.w * q.ax;
                    b += q.w * q.bx;
                    c += q.w * q.by;
                    w += q.w;
                }
            r.metric[i * r.w + j] = {a / w, b / w, c / w, w * .25f};
        }
}
static Vec blend(Vec a, Vec b, float t) {
    return a + (b - a) * t;
}
static void grow(const Grid &small, Grid &g) {
    int w = small.w + 1;
#pragma omp parallel for
    for (int y = 0; y <= g.h; y++)
        for (int x = 0; x <= g.w; x++) {
            int i = y / 2 * w + x / 2;
            float fx = .5f * (x & 1), fy = .5f * (y & 1);
            int a = i + (x & 1), b = i + w * (y & 1);
            g.d[y * (g.w + 1) + x] = blend(blend(small.d[i], small.d[a], fx),
                                           blend(small.d[b], small.d[b + (x & 1)], fx), fy) *
                                     2.f;
        }
}
// Mix a symmetric Dirichlet gradient with the length-preserving targets.
// In local coordinates R = [ax bx; 0 by] represents the input metric.
// J = [dx dy] R^-1. Differentiate tr(J^T J)(1+det(J)^-2)/8. Cap the
// step with the largest inverse singular stretch. The guard handles
// nearly singular cells after the solve, before any inverse sampling.
static void dirichlet(Rest &a, Vec dx, Vec dy, Vec &u, Vec &v) {
    if (a.w > .0007f) {
        // Symmetric Dirichlet force for the differential from
        // the observed tangent triangle to our sheet grid.
        float i = 1 / a.ax, j = 1 / a.by, k = -a.bx * i * j;
        Vec m = dx * i, n = dx * k + dy * j;
        float det = m.det(n);
        if (det > .18f && det < 4) {
            float T = m.dot(m) + n.dot(n);
            float inv = 1 / det, inv2 = inv * inv;
            float f = (1 + inv2) * .25f, h = T * .25f * inv * inv2;
            Vec g1 = m * f - Vec{n.y, -n.x} * h, g2 = n * f - Vec{-m.y, m.x} * h;
            Vec gu = g1 * i + g2 * k, gv = g2 * j;
            // Upper weight from inverse least singular stretch.
            float chi = (T + sqrtf(max(0.f, T * T - 4 * det * det))) * .5f * inv2;
            float lip = max(.8f, (1 + chi) * (1 + sqrtf(chi)) * .25f * max(i * i + k * k, j * j));
            constexpr float alpha = .14f;
            float wt = (1 - alpha) + alpha * lip;
            u = (u * (1 - alpha) + ((dx - Vec{1, 0}) * lip - gu) * alpha) * (1 / wt);
            v = (v * (1 - alpha) + ((dy - Vec{0, 1}) * lip - gv) * alpha) * (1 / wt);
            a.w *= wt;
        }
    }
}

// For each cell, form the local best-fitting rotation using the 2D
// cross-covariance. The two axes may rotate independently as coupling tends
// to zero. Set coupling to one for the full rigidity penalty. A red-black
// relaxation integrates the resulting edge targets with a weak screen.
static void solve(Grid &g, float screen, int rounds, int sweeps, float anglePrior, float coupling,
                  float size) {
    int H = g.h, W = g.w, N = W + 1;
    vector<Edge> e(H * W);
    vector<float> wt(H * W);
    vector<Vec> rhs(g.d.size());
    Vec *d = g.d.data();
    for (int pass = 0; pass < rounds; pass++) {
        // Start near the least-squares fit. Reduce the influence of a
        // locally incompatible metric as the displacement converges.
        float t = min(1.f, pass / (.55f * rounds));
        float threshold = expf((1 - t) * logf(.12f) + t * logf(.010f));
#pragma omp parallel for schedule(static)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int k = y * N + x;
                Rest a = g.metric[y * W + x];
                Vec dx = (d[k + 1] - d[k] + (d[k + N + 1] - d[k + N])) * .5f + Vec{1, 0};
                Vec dy = (d[k + N] - d[k] + (d[k + N + 1] - d[k + 1])) * .5f + Vec{0, 1};
                Vec r = {dx.x * a.ax + dy.x * a.bx + dy.y * a.by + anglePrior,
                         dx.y * a.ax + dy.y * a.bx - dy.x * a.by};
                r = r * (1.f / max(.01f, r.length()));
                Vec desiredU = r * a.ax, desiredV = r * a.bx + Vec{-r.y, r.x} * a.by;
                Vec u = dx + (desiredU - dx) * coupling;
                Vec v = dy + (desiredV - dy) * coupling;
                u = u * (size * a.ax / max(.03f, u.length())) - Vec{1, 0};
                v = v * (size * desiredV.length() / max(.03f, v.length())) - Vec{0, 1};
                dirichlet(a, dx, dy, u, v);
                if (a.w >= .0006f) {
                    auto au = desiredU - dx, av = desiredV - dy;
                    float res = au.dot(au) + av.dot(av);
                    float f = threshold / sqrtf(threshold * threshold + res);
                    // Extreme stretch must still pull on its neighbors.
                    float barrier = min(1.f, res / (.29f * .29f));
                    float weight = .008f + (1.f - .008f) * f * f / (.65f + (1.f - .65f) * f);
                    a.w *= weight + .25f * barrier;
                }
                // Keep the outside of the strip connected across empty margins.
                if (x == 0 || x + 1 == W || y == 0 || y + 1 == H)
                    a.w = max(a.w, .03f);
                wt[y * W + x] = a.w;
                e[y * W + x] = {u * a.w, v * a.w};
            }
#pragma omp parallel for schedule(static)
        for (int y = 0; y <= H; y++)
            for (int x = 0; x <= W; x++) {
                int i = y * W + x;
                Vec b{};
                if (y && x)
                    b = b + e[i - 1 - W].u + e[i - 1 - W].v;
                if (y && x < W)
                    b = b - e[i - W].u + e[i - W].v;
                if (y < H && x)
                    b = b + e[i - 1].u - e[i - 1].v;
                if (y < H && x < W)
                    b = b - e[i].u - e[i].v;
                rhs[y * N + x] = b;
            }
        auto weight = [&](int i) { return wt[i]; };
        for (int j = 0; j < 2 * sweeps; j++) {
#pragma omp parallel for schedule(static)
            for (int y = 0; y <= H; y++) {
                int x = (y + j) & 1;
                // Preserve the boundary stencil exactly. Interior knots have all four
                // neighbors and can skip the tests in each red-black sweep.
                auto edge = [&](int x) {
                    int i = y * W + x, k = y * N + x;
                    float a = (y && x) ? weight(i - W - 1) : 0,
                          b = (y && x < W) ? weight(i - W) : 0;
                    float c = (y < H && x) ? weight(i - 1) : 0,
                          z = (y < H && x < W) ? weight(i) : 0;
                    Vec t = rhs[k];
                    if (x)
                        t = t + d[k - 1] * (a + c);
                    if (x < W)
                        t = t + d[k + 1] * (b + z);
                    if (y)
                        t = t + d[k - N] * (a + b);
                    if (y < H)
                        t = t + d[k + N] * (c + z);
                    Vec update = t * (1.f / (2 * (a + b + c + z) + screen));
                    d[k] = d[k] + (update - d[k]) * 1.55f;
                };
                if (!y || y == H || W < 3) {
                    for (; x <= W; x += 2)
                        edge(x);
                    continue;
                }
                if (!x) {
                    edge(0);
                    x += 2;
                }
#ifdef VESUVIUS_REGRID_NEON
                // Four knots at x, x+2, x+4, x+6 share no writes. Read only the
                // opposite color from adjacent rows to avoid racing another worker.
                static_assert(sizeof(Vec) == 2 * sizeof(float));
                for (; x + 6 < W; x += 8) {
                    int i = y * W + x, k = y * N + x;
                    auto row0 = vld2q_f32(wt.data() + i - W - 1),
                         row1 = vld2q_f32(wt.data() + i - 1);
                    auto a = row0.val[0], b = row0.val[1], c = row1.val[0], z = row1.val[1];
                    auto left = a + c, right = b + z, top = a + b, bottom = c + z;
                    auto inv = vdupq_n_f32(1.f) / (2.f * (a + b + c + z) + screen);
                    // Pack two adjacent same-color Vecs as [x0, y0, x1, y1].
                    auto pair = [](const Vec *p) {
                        return vcombine_f32(vld1_f32(&p[0].x), vld1_f32(&p[2].x));
                    };
                    auto block = [&](int pos, auto split) {
                        auto t = pair(rhs.data() + pos);
                        t = t + pair(d + pos - 1) * split(left);
                        t = t + pair(d + pos + 1) * split(right);
                        t = t + pair(d + pos - N) * split(top);
                        t = t + pair(d + pos + N) * split(bottom);
                        auto update = t * split(inv), orig = pair(d + pos);
                        auto result = orig + (update - orig) * 1.55f;
                        vst1_f32(&d[pos].x, vget_low_f32(result));
                        vst1_f32(&d[pos + 2].x, vget_high_f32(result));
                    };
                    block(k, [](float32x4_t v) { return vzip1q_f32(v, v); });
                    block(k + 4, [](float32x4_t v) { return vzip2q_f32(v, v); });
                }
#endif
                for (; x < W; x += 2) {
                    int i = y * W + x, k = y * N + x;
                    float a = wt[i - W - 1], b = wt[i - W], c = wt[i - 1], z = wt[i];
                    Vec t = rhs[k];
                    t = t + d[k - 1] * (a + c);
                    t = t + d[k + 1] * (b + z);
                    t = t + d[k - N] * (a + b);
                    t = t + d[k + N] * (c + z);
                    Vec update = t * (1.f / (2 * (a + b + c + z) + screen));
                    d[k] = d[k] + (update - d[k]) * 1.55f;
                }
                if (x == W)
                    edge(x);
            }
        }
    }
}
extern "C" int fit(int h, int w, int step, const Point *p, const uint8_t *m, float screen,
                   float hole, int rounds, int sweeps, float prior, float coupling, float size,
                   Vec *out) try {
    int height = (h + step - 1) / step, width = (w + step - 1) / step;
    vector<Grid> levels;
    levels.emplace_back(height, width);
    build(levels.front(), p, m, h, w, step, hole, 1.f);
    while (levels.back().h >= 8 && levels.back().w >= 8 && levels.size() < 7) {
        const int a = levels.back().h, b = levels.back().w;
        levels.emplace_back((a + 1) / 2, (b + 1) / 2);
        shrink(levels[levels.size() - 2], levels.back());
    }
    for (int lvl = int(levels.size()) - 1; lvl >= 0; --lvl) {
        if (lvl + 1 < int(levels.size()))
            grow(levels[lvl + 1], levels[lvl]);
        // A partly observed cell should not tie opposite sides of a tear as
        // strongly as an intact patch. Reduce its weight after coarsening.
        for (auto &metric : levels[lvl].metric) {
            float w = clamp(metric.w - hole, 0.f, 1.f);
            metric.w = hole + w * w * w;
        }
        bool fine = lvl == 0;
        solve(levels[lvl], screen * float(1 << (2 * lvl)), fine ? 18 : rounds, fine ? 4 : sweeps,
              prior, coupling, size);
    }
    auto &g = levels.front();
    // Dampen sharp changes in knot spacing while preserving locally affine
    // displacements. Use the same five tap filter in each direction.
    {
        vector<Vec> tmp(g.d.size());
        for (int axis : {1, g.w + 1}) {
#pragma omp parallel for schedule(static)
            for (int y = 0; y <= g.h; ++y)
                for (int x = 0; x <= g.w; ++x) {
                    int i = y * (g.w + 1) + x, pos = axis == 1 ? x : y, end = axis == 1 ? g.w : g.h;
                    auto val = [&](int k) {
                        return g.d[i + axis * (clamp(pos + k, 0, end) - pos)];
                    };
                    tmp[i] =
                        ((val(-2) + val(2)) + (val(-1) + val(1)) * 4.f + val(0) * 6.f) * .0625f;
                }
            g.d.swap(tmp);
        }
    }
    for (size_t i = 0; i < g.d.size(); i++)
        out[i] = g.d[i] * step;
    return 0;
} catch (...) {
    return -1;
}
// The determinant of a bilinear map is affine in the two coordinates.
// Its minimum on the unit square is attained at one of the corners.
static float minjac(Vec du, Vec dv, Vec shear) {
    float d = du.det(dv);
    return d + min(0.f, du.det(shear)) + min(0.f, shear.det(dv));
}
static float lower(Vec u, Vec v) {
    // Smaller eigenvalue of the symmetric part of the 2x2 derivative.
    float a = u.x - v.y, b = u.y + v.x;
    return .5f * (u.x + v.y - sqrtf(a * a + b * b));
}

static void compress(Vec &a, Vec &b, Vec &c, float sx, float sy, float pitch, float threshold) {
    Vec u = (b - a) * sx + Vec{pitch, 0}, v = (c - a) * sy + Vec{0, pitch};
    float val = lower(u, v);
    if (val >= threshold)
        return;
    float z = (u.y + v.x) * .5f;
    Vec n = u.x < v.y ? Vec{v.y - val, -z} : Vec{-z, u.x - val};
    float length = n.length();
    n = length > 1e-7f ? n * (1.f / length) : Vec{1, 0};
    float dx = sx * n.x, dy = sy * n.y;
    Vec d = n * ((threshold - val) / (1 + (dx + dy) * (dx + dy)));
    a = a - d * (dx + dy);
    b = b + d * dx;
    c = c + d * dy;
}

// Each deficient corner is projected along its most compressed planar
// direction. The small positive floor on the symmetric part excludes
// locally reversed directions that a determinant alone cannot see.
extern "C" int guard_symmetric(int h, int w, float pitch, Vec *field, float bound) try {
    vector<int> current, next;
    vector<uint8_t> in(w * h);
    float target = pitch * pitch * bound;
    auto bad = [&](int i) {
        Vec a = field[i], b = field[i + 1], c = field[i + w], d = field[i + w + 1];
        Vec u = b - a + Vec{pitch, 0}, v = c - a + Vec{0, pitch}, s = d - b - (c - a);
        if (!(minjac(u, v, s) >= target))
            return true;
        constexpr float floor = .015f;
        return !(lower(u, v) > floor * pitch && lower(u, v + s) > floor * pitch &&
                 lower(u + s, v) > floor * pitch && lower(u + s, v + s) > floor * pitch);
    };
    for (int y = 0; y < h - 1; y++)
        for (int x = 0; x < w - 1; x++)
            if (bad(y * w + x))
                current.push_back(y * w + x);
    for (int pass = 0; pass <= 2000; pass++) {
        if (current.empty())
            return pass;
        for (int i : current) {
            if (!bad(i))
                continue;
            Vec &a = field[i], &b = field[i + 1], &c = field[i + w], &d = field[i + w + 1];
            float t = sqrtf(target) * 1.12f;
            compress(a, b, c, 1, 1, pitch, t);
            compress(b, a, d, -1, 1, pitch, t);
            compress(c, d, a, 1, -1, pitch, t);
            compress(d, c, b, -1, -1, pitch, t);
            int x = i % w, y = i / w;
            for (int j = max(y - 1, 0); j <= min(y + 1, h - 2); j++)
                for (int k = max(x - 1, 0); k <= min(x + 1, w - 2); k++) {
                    int id = j * w + k;
                    if (!in[id]) {
                        in[id] = 1;
                        next.push_back(id);
                    }
                }
        }
        current.clear();
        for (int i : next) {
            in[i] = 0;
            if (bad(i))
                current.push_back(i);
        }
        next.clear();
    }
    return -1;
} catch (...) {
    return -1;
}
struct Precise {
    double x, y;
    Precise operator+(Precise r) const { return {x + r.x, y + r.y}; }
    Precise operator-(Precise r) const { return {x - r.x, y - r.y}; }
    Precise operator*(double f) const { return {x * f, y * f}; }
    double dot(Precise b) const { return x * b.x + y * b.y; }
    double det(Precise b) const { return x * b.y - y * b.x; }
    double length() const { return sqrt(dot(*this)); }
};
// Local orientation plus a simple outer boundary suffices for a
// one-to-one deformation. Hash the boundary edges by their bounding
// boxes. Even a crossing in the empty margin would invalidate the map.
static bool simple(int rows, int cols, int step, const Vec *field) {
    vector<Precise> p;
    auto add = [&](int y, int x) {
        Vec v = field[y * (cols + 1) + x];
        p.push_back({double(x * step) + v.x, double(y * step) + v.y});
    };
    for (int x = 0; x < cols; x++)
        add(0, x);
    for (int y = 0; y < rows; y++)
        add(y, cols);
    for (int x = cols; x > 0; x--)
        add(rows, x);
    for (int y = rows; y > 0; y--)
        add(y, 0);
    int n = int(p.size());
    p.push_back(p[0]);
    unordered_map<uint64_t, vector<int>> bins;
    auto key = [](int x, int y) { return (uint64_t(uint32_t(x)) << 32) | uint32_t(y); };
    auto side = [](Precise a, Precise b, Precise c) { return (b - a).det(c - a); };
    for (int i = 0; i < n; ++i) {
        auto a = p[i], b = p[i + 1];
        int x1 = int(floor(min(a.x, b.x) / 16)), x2 = int(floor(max(a.x, b.x) / 16));
        int y1 = int(floor(min(a.y, b.y) / 16)), y2 = int(floor(max(a.y, b.y) / 16));
        if (x2 - x1 > 256 || y2 - y1 > 256)
            return false;
        auto c = p[(i + 2) % n];
        if (side(a, b, c) == 0 && (b - a).dot(c - b) <= 0)
            return false;
        for (int x = x1; x <= x2; x++)
            for (int y = y1; y <= y2; y++) {
                auto &v = bins[key(x, y)];
                for (int j : v) {
                    if (j == i - 1 || (j == 0 && i == n - 1))
                        continue;
                    auto c = p[j], d = p[j + 1];
                    if (min(a.x, b.x) > max(c.x, d.x) || min(c.x, d.x) > max(a.x, b.x) ||
                        min(a.y, b.y) > max(c.y, d.y) || min(c.y, d.y) > max(a.y, b.y))
                        continue;
                    if (side(a, b, c) * side(a, b, d) <= 0 && side(c, d, a) * side(c, d, b) <= 0)
                        return false;
                }
                v.push_back(i);
            }
    }
    return true;
}
// Rasterize each convex cell with half-open edges. Invert the bilinear
// map analytically in local double precision, avoiding loss of low bits
// at the far end of a 100,000-column strip. Interpolate only inside the
// nearest measured site's regular neighborhood.
extern "C" int sample(int h, int w, int step, const Point *p, const uint8_t *m, const Vec *f, int H,
                      int W, int y0, int x0, Point *q, uint8_t *ok, int32_t *origin,
                      const Point *normals, int8_t *encoded, int64_t *normal_stats) try {
    const int rows = (h + step - 1) / step, cols = (w + step - 1) / step, S = cols + 1;
    if (!simple(rows, cols, step, f))
        return -2;
    int bad = 0, folded = 0;
    int64_t opposed = 0, nearest = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : bad, opposed, nearest) reduction(| : folded)
    for (int y = 0; y < rows; y++)
        for (int x = 0; x < cols; x++) {
            int i = y * S + x;
            auto at = [&](int j, int dx, int dy) {
                return Precise{double(f[j].x) + dx, double(f[j].y) + dy};
            };
            Precise a = at(i, 0, 0), b = at(i + 1, step, 0), c = at(i + S, 0, step),
                    d = at(i + S + 1, step, step);
            Precise u = b - a, v = c - a, s = d - b - (c - a);
            if (!(u.det(v) > 0 && u.det(d - b) > 0 && (d - c).det(v) > 0 &&
                  (d - c).det(d - b) > 0)) {
                folded = 1;
                continue;
            }
            int ybase = y * step - y0, xbase = x * step - x0;
            int top = max(0, ybase + int(ceil(min({a.y, b.y, c.y, d.y}))));
            int base = min(H - 1, ybase + int(floor(max({a.y, b.y, c.y, d.y}))));
            int left = max(0, xbase + int(ceil(min({a.x, b.x, c.x, d.x}))));
            int right = min(W - 1, xbase + int(floor(max({a.x, b.x, c.x, d.x}))));
            double j0 = u.det(v), j1 = u.det(s);
            for (int yy = top; yy <= base; yy++)
                for (int xx = left; xx <= right; xx++) {
                    Precise pix{double(xx - xbase), double(yy - ybase)}, target = pix - a;
                    // Subtract integers before adding displacements, so both cells see
                    // the same endpoints on every shared edge, even for tiny shifts.
                    int dx = xbase - xx, dy = ybase - yy;
                    auto A = at(i, dx, dy), B = at(i + 1, dx + step, dy),
                         C = at(i + S, dx, dy + step), D = at(i + S + 1, dx + step, dy + step);
                    if (A.det(B) < 0 || C.det(A) < 0 || C.det(D) >= 0 || D.det(B) >= 0)
                        continue;
                    // Solve the quadratic in the first component. Positive determinant
                    // selects the positive derivative root. Use the stable form near zero.
                    double rhs = target.det(v), lin = j0 - target.det(s);
                    double disc = sqrt(max(0., lin * lin + 4 * j1 * rhs));
                    double tx = lin >= 0 ? 2 * rhs / (lin + disc) : (disc - lin) / (2 * j1);
                    Precise e = v + s * tx;
                    double ty = (target - u * tx).dot(e) / e.dot(e);
                    Precise err = target - (u * tx + e * ty);
                    if (!(err.dot(err) < 1e-14 && tx >= -1e-8 && ty >= -1e-8 && tx <= 1.00000001 &&
                          ty <= 1.00000001)) {
                        bad++;
                        continue;
                    }
                    double fx = tx * step, fy = ty * step;
                    int ix = int(floor(fx + .5)), iy = int(floor(fy + .5));
                    int X = x * step + ix, Y = y * step + iy;
                    if (X < 0 || Y < 0 || X >= w || Y >= h || !m[Y * w + X])
                        continue;
                    int k = yy * W + xx;
                    // A malformed field can introduce competing writes. Only
                    // the first worker writes this pixel. The OpenMP join makes
                    // all writes visible before the caller can read the mask.
                    if (__atomic_exchange_n(ok + k, uint8_t(1), __ATOMIC_RELAXED)) {
                        bad++;
                        continue;
                    }
                    int j = Y * w + X;
                    Point center = p[j];
                    float qx = float(fx - ix), qy = float(fy - iy);
                    int sx = qx < 0 ? -1 : 1, sy = qy < 0 ? -1 : 1;
                    qx = abs(qx);
                    qy = abs(qy);
                    float sum = (1 - qx) * (1 - qy);
                    Point add{0, 0, 0};
                    Point n = normals ? normals[j] * sum : Point{};
                    auto disp = [&](int pos, float wgt, float lim) {
                        if (!m[pos])
                            return false;
                        Point v = p[pos] - center;
                        if (v.dot(v) >= lim || v.dot(v) <= 16)
                            return false;
                        if (normals) {
                            if (normals[j].dot(normals[pos]) < 0) {
                                if (wgt > 0)
                                    ++opposed;
                                return false;
                            }
                            n = n + normals[pos] * wgt;
                        }
                        add = add + v * wgt;
                        sum += wgt;
                        return true;
                    };
                    bool hor = X + sx >= 0 && X + sx < w && disp(j + sx, qx * (1 - qy), 256);
                    bool ver = Y + sy >= 0 && Y + sy < h && disp(j + w * sy, qy * (1 - qx), 256);
                    bool quad = false;
                    if (hor && ver && m[j + sx + w * sy]) {
                        int far = j + sx + w * sy;
                        Point east = p[j + sx], south = p[j + w * sy];
                        Point c = p[far] - south, d = p[far] - east;
                        quad = min(c.dot(c), d.dot(d)) > 16 && max(c.dot(c), d.dot(d)) < 256 &&
                               oriented(east - center, south - center, c, d) &&
                               disp(far, qx * qy, 512);
                    }
                    Point baseval = center + add * (1 / sum);
                    // Curvature correction needs a supported smooth four-point stencil.
                    // Fall back to the local blend at holes, folds and sharp relief.
                    if (quad && X >= 2 && Y >= 2 && X < w - 2 && Y < h - 2) {
                        auto curvature = [&](int a, int b, int c, int d, float t) -> Point {
                            if (!(m[a] && m[b] && m[c] && m[d]))
                                return Point{};
                            Point x = p[b] - p[a], y = p[c] - p[b], z = p[d] - p[c];
                            Point v = y - x, k = z - y;
                            if (min({x.dot(x), y.dot(y), z.dot(z)}) <= 16 ||
                                max({x.dot(x), y.dot(y), z.dot(z)}) >= 256 || v.dot(v) > 16 ||
                                k.dot(k) > 16)
                                return Point{};
                            return (v * (1 - t) + k * t) * (-.5f * t * (1 - t));
                        };
                        int syw = sy * w;
                        Point c0 = curvature(j - sx, j, j + sx, j + 2 * sx, qx);
                        Point c1 =
                            curvature(j - sx + syw, j + syw, j + sx + syw, j + 2 * sx + syw, qx);
                        Point c2 = curvature(j - syw, j, j + syw, j + 2 * syw, qy);
                        Point c3 =
                            curvature(j - syw + sx, j + sx, j + sx + syw, j + sx + 2 * syw, qy);
                        baseval = baseval + (c0 * (1 - qy) + c1 * qy + c2 * (1 - qx) + c3 * qx);
                    }
                    q[k] = baseval;
                    if (normals) {
                        float len = n.len();
                        if (!(len >= .65f * sum && n.dot(normals[j]) > 0)) {
                            // Do not infer a normal through a crease. Preserve
                            // both position and normal of the nearest actual
                            // observation rather than extending a neighboring face.
                            ++nearest;
                            q[k] = center;
                            n = normals[j];
                            len = n.len();
                        }
                        n = n * (127.f / len);
                        int8_t *dest = encoded + 3 * int64_t(k);
                        dest[0] = int8_t(nearbyintf(n.z));
                        dest[1] = int8_t(nearbyintf(n.y));
                        dest[2] = int8_t(nearbyintf(n.x));
                    }
                    if (origin)
                        origin[k] = j;
                }
        }
    if (normal_stats) {
        normal_stats[0] = opposed;
        normal_stats[1] = nearest;
    }
    return folded ? -3 : bad;
} catch (...) {
    return -1;
}

#ifdef VESUVIUS_REGRID_NEON
namespace {
static_assert(sizeof(Point) == 3 * sizeof(float));
// Each lane is two columns from the next and is updated in the
// same phase of the original four-color smoother. Neighboring
// rows are never updated in this phase.
using F = float32x4_t;
using U = uint32x4_t;
static inline F four(float x) { return vdupq_n_f32(x); }
struct P4 {
    F z, y, x;
    P4 operator+(P4 r) const { return {z + r.z, y + r.y, x + r.x}; }
    P4 operator-(P4 r) const { return {z - r.z, y - r.y, x - r.x}; }
    P4 operator*(F f) const { return {z * f, y * f, x * f}; }
    F dot(P4 b) const { return z * b.z + y * b.y + x * b.x; }
    F sq() const { return dot(*this); }
    P4 cross(P4 b) const { return {y * b.x - b.y * x, x * b.z - b.x * z, z * b.y - b.z * y}; }
    static P4 load(const Point *p) {
        auto a = vld3q_f32(&p[0].z), b = vld3q_f32(&p[4].z);
        return {vuzp1q_f32(a.val[0], b.val[0]), vuzp1q_f32(a.val[1], b.val[1]),
                vuzp1q_f32(a.val[2], b.val[2])};
    }
    void store(Point *p) const {
        float32x4x3_t s = {{z, y, x}};
        vst3q_lane_f32(&p[0].z, s, 0);
        vst3q_lane_f32(&p[2].z, s, 1);
        vst3q_lane_f32(&p[4].z, s, 2);
        vst3q_lane_f32(&p[6].z, s, 3);
    }
    P4 blend(U mask, P4 r) const {
        return {vbslq_f32(mask, z, r.z), vbslq_f32(mask, y, r.y), vbslq_f32(mask, x, r.x)};
    }
};
// Read the even bytes of eight mask cells, testing for any nonzero value.
static inline U support(const uint8_t *m) {
    return vtstq_u32(vreinterpretq_u32_u16(vmovl_u8(vld1_u8(m))), vdupq_n_u32(255));
}
static inline void fair4(int w, const Point *p, const uint8_t *m, Point *q, float tangent_limit,
                         float normal_limit, float diag, float lap) {
    U ok = support(m) & support(m - 1) & support(m + 1) & support(m - w) & support(m + w);
    if (!vmaxvq_u32(ok))
        return;
    P4 origin = P4::load(p), base = P4::load(q);
    P4 a = P4::load(p + 1) - origin, b = P4::load(p + w) - origin, c = origin - P4::load(p - 1),
       d = origin - P4::load(p - w);
    P4 n = (a + c).cross(b + d);
    ok &= vcgeq_f32(n.sq(), four(10000)) & vcgeq_f32(a.dot(c), four(18)) &
          vcgeq_f32(b.dot(d), four(18));
    n = n * (four(1) / vsqrtq_f32(vmaxq_f32(four(1), n.sq())));
    P4 force{};
    F k = four(0);
    auto add = [&](int j, bool diag_edge, F t) {
        U good =
            vcgeq_f32(t, four(diag_edge ? 32 : 16)) & vcleq_f32(t, four(diag_edge ? 512 : 256));
        if (diag_edge)
            good &= support(m + j);
        else
            ok &= good;
        P4 e = P4::load(q + j) - base;
        F wt = four(diag_edge ? diag : 1.f), penalty = four(diag_edge ? 0.f : lap);
        F f = wt * (four(1) - four(diag_edge ? 11.3137085f : 8.f) /
                                  vsqrtq_f32(vmaxq_f32(four(.01f), e.sq()))) +
              penalty;
        P4 sum = force + e * f;
        F plus = k + (wt * .5f + penalty);
        force = diag_edge ? sum.blend(good, force) : sum;
        k = diag_edge ? vbslq_f32(good, plus, k) : plus;
    };
    add(1, false, a.sq());
    add(-1, false, c.sq());
    add(w, false, b.sq());
    add(-w, false, d.sq());
    add(w + 1, true, (P4::load(p + w + 1) - origin).sq());
    add(w - 1, true, (P4::load(p + w - 1) - origin).sq());
    add(-w + 1, true, (P4::load(p - w + 1) - origin).sq());
    add(-w - 1, true, (P4::load(p - w - 1) - origin).sq());
    P4 r = (base - origin) + force * (four(.88f) / k);
    F off = n.dot(r);
    P4 tn = r - n * off;
    tn = tn *
         vminq_f32(four(1.f), four(tangent_limit) / vsqrtq_f32(vmaxq_f32(four(1.e-9f), tn.sq())));
    // Match std::clamp on ties, including signed zeros.
    auto clipped = vbslq_f32(vcltq_f32(off, four(-normal_limit)), four(-normal_limit), off);
    clipped = vbslq_f32(vcgtq_f32(off, four(normal_limit)), four(normal_limit), clipped);
    (origin + tn + n * clipped).blend(ok, base).store(q);
}
} // namespace
#endif

// The refinement works in the scan frame, in voxels. Its spring
// forces favor an 8-voxel square, with a smaller bending penalty.
// Skip a vertex if any cardinal edge is broken or folds back.
extern "C" int fair(int h, int w, const Point *p, const uint8_t *m, Point *q, int rounds,
                    float tangent_limit, float normal_limit, float diag, float lap) {
    // Four colors keep all eight neighbors immutable within each sweep.
    for (int pass = 0; pass < rounds; pass++)
        for (int phase = 0; phase < 4; phase++) {
#pragma omp parallel for schedule(static)
            for (int y = 1 + (phase / 2); y < h - 1; y += 2) {
                int x = 1 + (phase % 2);
#ifdef VESUVIUS_REGRID_NEON
                // The right neighbor load reads through x+8. Leave a scalar tail.
                for (; x + 8 < w; x += 8) {
                    int i = y * w + x;
                    fair4(w, p + i, m + i, q + i, tangent_limit, normal_limit, diag, lap);
                }
#endif
                for (; x < w - 1; x += 2) {
                    int i = y * w + x;
                    if (!m[i] || !m[i + 1] || !m[i - 1] || !m[i - w] || !m[i + w])
                        continue;
                    Point a = p[i + 1] - p[i], b = p[i + w] - p[i], c = p[i] - p[i - 1],
                           d = p[i] - p[i - w];
                    Point u = a + c, v = b + d, n = u.cross(v);
                    if (n.norm2() < 10000 || a.dot(c) < 18 || b.dot(d) < 18)
                        continue;
                    n = n * (1.f / sqrtf(n.norm2()));
                    // Only interior vertices have a reliable local tangent plane.
                    Point force{};
                    float k = 0;
                    bool bad = false;
                    for (int j : {1, -1, w, -w, w + 1, w - 1, -w + 1, -w - 1}) {
                        bool D = (j != 1 && j != -1 && j != w && j != -w);
                        if (D && !m[i + j])
                            continue;
                        float t = (p[i + j] - p[i]).norm2();
                        if (t < (D ? 32 : 16) || t > (D ? 512 : 256)) {
                            if (!D)
                                bad = true;
                            continue;
                        }
                        Point e = q[i + j] - q[i];
                        float l2 = e.norm2();
                        float wt = D ? diag : 1;
                        force = force +
                                e * (wt * (1 - (D ? 11.3137085f : 8.f) / sqrtf(max(0.01f, l2))) +
                                     (D ? 0 : lap));
                        k += wt * .5f + (D ? 0 : lap);
                    }
                    if (bad)
                        continue;
                    Point r = (q[i] - p[i]) + force * (.88f / k);
                    // Both displacement limits refer to the unchanged stage input,
                    // so more iterations cannot carry the point farther away.
                    float off = n.dot(r);
                    Point tn = r - n * off;
                    tn = tn * min(1.f, tangent_limit / sqrtf(max(1.e-9f, tn.norm2())));
                    q[i] = p[i] + tn + n * clamp(off, -normal_limit, normal_limit);
                }
            }
        }
    return 0;
}

// Adjust only the interior of a fully measured patch. Measure the symmetric
// Dirichlet energy of both triangulations around a point, at unit grid spacing.
// Store the original face normals as orientation constraints during line search.
struct Ring {
    Point grad{};
    float sum = 0, peak = 0;
    int folds = 0;
    float min_stretch = 1;
    Point normals[12];

    template <bool evaluate> bool face(int id, Point u, Point v, bool center, const Ring *old) {
        Point normal = u.cross(v);
        float det2 = normal.norm2();
        if (!(det2 > 1e-6f))
            return false;
        if constexpr (evaluate) {
            if (normal.dot(old->normals[id]) <= 0)
                return false;
        }
        normals[id] = normal;
        float a = u.norm2(), b = v.norm2(), t = a + b, inv = 1.f / det2;
        float energy = .5f * t * (1 + inv);
        float s2 = 2 * det2 / (t + sqrtf(max(0.f, t * t - 4 * det2)));
        min_stretch = min(min_stretch, s2);
        sum += energy;
        peak = max(peak, energy);
        if constexpr (!evaluate) {
            float k = t * inv * inv, c = k * u.dot(v);
            Point gu = u * (1 + inv - k * b) + v * c;
            if (center)
                grad = grad - gu - (v * (1 + inv - k * a) + u * c);
            else
                grad = grad + gu;
        }
        return true;
    }

    template <bool evaluate> bool score(const Point *q, int w, Point pos, const Ring *old) {
        int d[4] = {1, w, -1, -w};
        for (int i = 0; i < 4; i++) {
            int u = d[i], v = d[(i + 1) & 3], k = i * 3;
            Point x = (q[u] - pos) * .125f, y = (q[v] - pos) * .125f, z = (q[u + v] - pos) * .125f;
            if (!face<evaluate>(k, x, y, true, old) ||
                !face<evaluate>(k + 1, x * (-1), z - x, false, old) ||
                !face<evaluate>(k + 2, y * (-1), z - y, false, old))
                return false;
            // The two endpoint triangles were evaluated in opposite orders.
            // Keep each previously coherent diagonal coherent independently.
            if (normals[k + 1].dot(normals[k + 2]) >= 0)
                folds |= 1 << (2 * i);
            if (normals[k].dot((y - z).cross(x - z)) <= 0)
                folds |= 2 << (2 * i);
        }
        return true;
    }
};

static bool supported(Point edge) {
    float d = edge.norm2();
    return d > 16 && d < 256;
}

// Neither the original samples nor the relaxed grid may have a hard cut
// in one of the four incident squares. Only the center moves.
static bool intact(const Point *q, int w) {
    int step[4] = {1, w, -1, -w};
    for (int i = 0; i < 4; ++i) {
        int u = step[i], v = step[(i + 1) & 3];
        if (!supported(q[u] - q[0]) || !supported(q[u + v] - q[u]) ||
            !supported(q[u + v] - q[v]))
            return false;
    }
    return true;
}

extern "C" int ridge(int h, int w, const Point *p, const uint8_t *m, Point *q, float target) {
    int moves = 0;
    for (int phase = 0; phase < 4; phase++) {
#pragma omp parallel for schedule(static) reduction(+ : moves)
        for (int y = 1 + phase / 2; y < h - 1; y += 2)
            for (int x = 1 + (phase % 2); x < w - 1; x += 2) {
                int k = y * w + x;
                const uint8_t *v = m + k;
                if (!(v[0] && v[1] && v[-1] && v[w] && v[-w] && v[w + 1] && v[w - 1] && v[-w + 1] &&
                      v[-w - 1]))
                    continue;
                Point *s = q + k;
                Point a = s[1] - *s, b = s[w] - *s, c = *s - s[-1], d = *s - s[-w];
                float lo = min(min(a.norm2(), b.norm2()), min(c.norm2(), d.norm2()));
                float hi = max(max(a.norm2(), b.norm2()), max(c.norm2(), d.norm2()));
                if (hi >= 256 || lo <= 16)
                    continue;
                float shear =
                    max(max(abs(a.dot(b)), abs(a.dot(d))), max(abs(c.dot(b)), abs(c.dot(d))));
                if (lo > 48 && hi < 84 && shear < 13 && a.dot(c) > 32 && b.dot(d) > 32)
                    continue;
                if (!intact(p + k, w) || !intact(s, w))
                    continue;
                Point n = (p[k + 1] - p[k - 1]).cross(p[k + w] - p[k - w]);
                if (n.norm2() < 10000)
                    continue;
                n = n * (1 / n.len());
                Ring base;
                if (!base.score<false>(s, w, *s, nullptr) || base.peak < target)
                    continue;
                Point g = base.grad - n * base.grad.dot(n);
                float len = g.len();
                if (!(len > 1e-4f))
                    continue;
                g = g * (min(1.75f / len, .35f));
                for (int j = 0; j < 4; j++, g = g * .5f) {
                    Point delta = (*s - p[k]) - g;
                    float z = n.dot(delta);
                    Point tang = delta - n * z;
                    Point trial = p[k] + tang * min(1.f, 2.f / max(1e-6f, tang.len())) +
                                  n * clamp(z, -.25f, .25f);
                    if (!supported(s[1] - trial) || !supported(s[-1] - trial) ||
                        !supported(s[w] - trial) || !supported(s[-w] - trial))
                        continue;
                    Ring r;
                    if (r.score<true>(s, w, trial, &base) && r.sum < base.sum - 1e-4f &&
                        r.peak <= base.peak && !(r.folds & ~base.folds) &&
                        r.min_stretch >= min(1.f / 7.84f, base.min_stretch)) {
                        *s = trial;
                        moves++;
                        break;
                    }
                }
            }
    }
    return moves;
}
