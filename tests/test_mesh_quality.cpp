// Tests for mesh_quality: the mean ratio of known tets, its invariances, the summary
// statistics (percentiles, volumes, diameters) and the input validation.

#include "common/mesh_quality.h"
#include "test_support.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

MeshProperties single_tet(const std::array<Vec3, 4>& p) {
    MeshProperties mesh;
    mesh.nodes.assign(p.begin(), p.end());
    mesh.elements = {{{0, 1, 2, 3}, 0}};
    mesh.materials = {{"one", 1, 0, false, {}}};
    mesh.neighbours = {MeshProperties::no_neighbours};
    return mesh;
}

const std::array<Vec3, 4> regular{{{1, 1, 1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, 1}}};   // positively oriented

// The mean ratio straight from its definition, for an independent check.
double mean_ratio_of(const std::array<Vec3, 4>& p) {
    const MeshProperties mesh = single_tet(p);
    const double v = signed_volume(mesh, {0, 1, 2, 3});
    double sum = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            for (int d = 0; d < 3; ++d) sum += (p[j][d] - p[i][d]) * (p[j][d] - p[i][d]);
    return 12 * std::pow(3 * v, 2.0 / 3.0) / sum;
}

void test_known_tets() {
    // A regular tet has mean ratio 1, whatever its position, size and orientation.
    CHECK_NEAR(mesh_quality(single_tet(regular)).mean_ratio[0], 1, 1e-14);
    std::array<Vec3, 4> moved{};
    const double c = std::cos(0.7), s = std::sin(0.7);
    for (int i = 0; i < 4; ++i) {
        const Vec3& p = regular[i];
        moved[i] = {1e3 * (c * p[0] - s * p[1]) + 5, 1e3 * (s * p[0] + c * p[1]) - 2, 1e3 * p[2] + 7};
    }
    const MeshQualityResult big = mesh_quality(single_tet(moved));
    CHECK_NEAR(big.mean_ratio[0], 1, 1e-12);
    CHECK_NEAR(big.info.h_min, 1e3 * std::sqrt(8.0), 1e-9);
    CHECK_NEAR(big.info.volume_total, 1e9 * 8.0 / 3.0, 1e-3);

    // The corner tet of the unit cube: edges 1, 1, 1, sqrt 2, sqrt 2, sqrt 2, volume 1/6.
    const std::array<Vec3, 4> corner{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    CHECK_NEAR(mesh_quality(single_tet(corner)).mean_ratio[0], 12 * std::pow(0.5, 2.0 / 3.0) / 9, 1e-14);

    // An arbitrary tet matches the definition; a sliver is close to 0.
    const std::array<Vec3, 4> odd{{{0.1, -0.2, 0.3}, {2.1, 0.4, -0.1}, {0.5, 1.7, 0.2}, {0.3, 0.6, 0.9}}};
    CHECK_NEAR(mesh_quality(single_tet(odd)).mean_ratio[0], mean_ratio_of(odd), 1e-14);
    const std::array<Vec3, 4> sliver{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 1e-4}}};
    const double q = mesh_quality(single_tet(sliver)).mean_ratio[0];
    CHECK(q > 0 && q < 0.01);
    CHECK_NEAR(q, mean_ratio_of(sliver), 1e-14);
}

void test_cube() {
    // Every Kuhn tet of a structured cube has edges 1, 1, 1, sqrt 2, sqrt 2, sqrt 3 (times 1/n)
    // and volume 1 / (6 n^3), so all statistics agree.
    const int n = 3;
    const MeshProperties mesh = cube_mesh(n);
    const MeshQualityResult r = mesh_quality(mesh);
    const double kuhn = 12 * std::pow(0.5, 2.0 / 3.0) / 10;
    CHECK(r.mean_ratio.size() == mesh.elements.size());
    for (const double q : r.mean_ratio) CHECK_NEAR(q, kuhn, 1e-13);
    CHECK(r.info.n_nodes == 64 && r.info.n_elements == 6 * 27);
    CHECK_NEAR(r.info.mean_ratio_min, kuhn, 1e-13);
    CHECK_NEAR(r.info.mean_ratio_p05, kuhn, 1e-13);
    CHECK_NEAR(r.info.mean_ratio_median, kuhn, 1e-13);
    CHECK_NEAR(r.info.mean_ratio_mean, kuhn, 1e-13);
    CHECK_NEAR(r.info.volume_total, 1, 1e-13);
    CHECK_NEAR(r.info.volume_min, 1.0 / (6 * 27), 1e-15);
    CHECK_NEAR(r.info.volume_max, 1.0 / (6 * 27), 1e-15);
    CHECK_NEAR(r.info.h_min, std::sqrt(3.0) / n, 1e-14);
    CHECK_NEAR(r.info.h_max, std::sqrt(3.0) / n, 1e-14);
    CHECK(r.info.warnings.empty() && r.info.time >= 0);
}

void test_percentiles() {
    // Three tets of mean ratio 1 (regular), kuhn (cube corner path) and a sliver, in that
    // order of the mesh but not of the values: p05 interpolates at 0.1 between the two lowest,
    // the median is the middle one, h_min / h_max are the shortest and longest diameters.
    MeshProperties mesh;
    const std::array<Vec3, 4> kuhn_tet{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {1, 1, 1}}};
    const std::array<Vec3, 4> sliver{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 1e-3}}};
    for (const auto* tet : {&regular, &kuhn_tet, &sliver}) {
        const uint32_t base = static_cast<uint32_t>(mesh.nodes.size());
        for (const auto& p : *tet) mesh.nodes.push_back(p);
        mesh.elements.push_back({{base, base + 1, base + 2, base + 3}, 0});
    }
    mesh.materials = {{"one", 1, 0, false, {}}};
    const MeshQualityResult r = mesh_quality(mesh);
    const double q_sliver = r.mean_ratio[2], q_kuhn = r.mean_ratio[1];
    CHECK(q_sliver < q_kuhn && q_kuhn < 1);
    CHECK_NEAR(r.info.mean_ratio_min, q_sliver, 0);
    CHECK_NEAR(r.info.mean_ratio_p05, q_sliver + 0.1 * (q_kuhn - q_sliver), 1e-15);
    CHECK_NEAR(r.info.mean_ratio_median, q_kuhn, 0);
    CHECK_NEAR(r.info.mean_ratio_mean, (1 + q_kuhn + q_sliver) / 3, 1e-15);
    CHECK_NEAR(r.info.h_min, std::sqrt(2 + 1e-6), 1e-14);   // the sliver (kuhn: sqrt 3)
    CHECK_NEAR(r.info.h_max, std::sqrt(8.0), 1e-14);     // regular tet, edge 2 sqrt 2
}

void test_extreme_scales() {
    // The mean ratio is scale invariant even where V^2 or the squared edges would overflow
    // (1e53) or underflow (1e-60) without rescaling each tet by its diameter.
    const std::array<Vec3, 4> odd{{{0.1, -0.2, 0.3}, {2.1, 0.4, -0.1}, {0.5, 1.7, 0.2}, {0.3, 0.6, 0.9}}};
    const double expected = mesh_quality(single_tet(odd)).mean_ratio[0];
    const double h = mesh_quality(single_tet(odd)).diameter[0];
    for (const double scale : {1e53, 1e-60}) {
        std::array<Vec3, 4> scaled{}, regular_scaled{};
        for (int i = 0; i < 4; ++i)
            for (int d = 0; d < 3; ++d) {
                scaled[i][d] = odd[i][d] * scale;
                regular_scaled[i][d] = regular[i][d] * scale;
            }
        const MeshQualityResult r = mesh_quality(single_tet(scaled));
        CHECK_NEAR(r.mean_ratio[0], expected, 1e-13);
        CHECK(std::isfinite(r.info.volume_total) && r.info.volume_total > 0);
        CHECK_NEAR(r.diameter[0] / scale, h, 1e-13);
        const MeshQualityResult reg = mesh_quality(single_tet(regular_scaled));
        CHECK_NEAR(reg.mean_ratio[0], 1, 1e-13);
        CHECK_NEAR(reg.volume[0] / (scale * scale * scale), 8.0 / 3.0, 1e-12);
        CHECK_NEAR(reg.info.h_max / scale, std::sqrt(8.0), 1e-13);
    }
    // Two tets whose volumes are representable but whose sum is not.
    MeshProperties huge;
    for (int t = 0; t < 2; ++t) {
        const uint32_t base = static_cast<uint32_t>(huge.nodes.size());
        for (const auto& p : regular) huge.nodes.push_back({p[0] * 3.4e102 + t, p[1] * 3.4e102, p[2] * 3.4e102});
        huge.elements.push_back({{base, base + 1, base + 2, base + 3}, 0});
    }
    huge.materials = {{"one", 1, 0, false, {}}};
    CHECK_THROWS(std::overflow_error, mesh_quality(huge), "total volume overflows");
}

void test_outputs() {
    // Per-tet volume and diameter are outputs; the Info summaries are their min / max / sum.
    const MeshProperties mesh = cube_mesh(2);
    const MeshQualityResult r = mesh_quality(mesh);
    CHECK(r.volume.size() == mesh.elements.size() && r.diameter.size() == mesh.elements.size());
    double total = 0;
    for (std::size_t k = 0; k < mesh.elements.size(); ++k) {
        CHECK_NEAR(r.volume[k], signed_volume(mesh, mesh.elements[k].node), 1e-15);
        CHECK_NEAR(r.diameter[k], std::sqrt(3.0) / 2, 1e-15);
        total += r.volume[k];
    }
    CHECK_NEAR(r.info.volume_total, total, 0);
}

void test_validation() {
    CHECK_THROWS(std::invalid_argument, mesh_quality(MeshProperties{}), "no tets");
    MeshProperties nan = single_tet(regular);
    nan.nodes[2][1] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(std::invalid_argument, mesh_quality(nan), "non-finite");
    MeshProperties index = single_tet(regular);
    index.elements[0].node[3] = 9;
    CHECK_THROWS(std::invalid_argument, mesh_quality(index), "names node 9");
    MeshProperties inverted = single_tet(regular);
    std::swap(inverted.elements[0].node[0], inverted.elements[0].node[1]);
    CHECK_THROWS(std::invalid_argument, mesh_quality(inverted), "must be positive");
    MeshProperties flat = single_tet({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}}});
    CHECK_THROWS(std::invalid_argument, mesh_quality(flat), "must be positive");
}

}   // namespace

int main() {
    test_known_tets();
    test_cube();
    test_percentiles();
    test_extreme_scales();
    test_outputs();
    test_validation();
    return finish("mesh quality");
}
