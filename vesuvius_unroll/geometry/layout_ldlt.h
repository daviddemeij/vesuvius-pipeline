// Included inside layout.cpp only when building with Eigen. The graph and
// screening stay fixed across rotations. Only the two right sides change.
class MetricFactor {
    using Matrix = Eigen::SparseMatrix<double>;
    using Pair = Eigen::Matrix<double, 2, Eigen::Dynamic>;
    Eigen::SimplicialLDLT<Matrix> factor;
    std::vector<int> index;
    int size = 0;

public:
    MetricFactor(int n, const std::vector<Spring>& springs, double screen)
        : index(n, -1) {
        if (!(screen > 0) || springs.empty())
            throw std::invalid_argument("empty or unscreened metric system");
        for (const auto& s : springs) index[s.a] = index[s.b] = 0;
        for (int& k : index) if (k == 0) k = size++;
        std::vector<double> diagonal(size, screen);
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(size + springs.size());
        for (const auto& s : springs) {
            const int a = index[s.a], b = index[s.b];
            entries.emplace_back(std::max(a, b), std::min(a, b), -double(s.w));
            diagonal[a] += s.w;
            diagonal[b] += s.w;
        }
        for (int i = 0; i < size; ++i) entries.emplace_back(i, i, diagonal[i]);
        Matrix laplacian(size, size);
        laplacian.setFromTriplets(entries.begin(), entries.end());
        factor.compute(laplacian);
        if (factor.info() != Eigen::Success || !(factor.vectorD().minCoeff() > 0))
            throw std::runtime_error("metric factorization failed");
    }

    void fit(F* frame, const std::vector<Spring>& springs) const {
        Pair rhs = Pair::Zero(2, size);
        for (const auto& s : springs) {
            Eigen::Vector2d d(double(s.w) * s.du, double(s.w) * s.dv);
            rhs.col(index[s.a]) -= d;
            rhs.col(index[s.b]) += d;
        }
        Eigen::MatrixXd x = factor.solve(rhs.transpose());
        if (factor.info() != Eigen::Success || !x.allFinite())
            throw std::runtime_error("metric solve failed");
        for (size_t i = 0; i < index.size(); ++i) {
            const int j = index[i];
            F& a = frame[i];
            a.u = a.u0 + (j < 0 ? 0. : x(j, 0));
            a.v = a.v0 + (j < 0 ? 0. : x(j, 1));
        }
    }
};
