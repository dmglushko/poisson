#include "common/mesh_quality.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

// Linear interpolation between order statistics of sorted values (numpy's default percentile).
double percentile(const std::vector<double>& sorted, double q) {
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double t = pos - static_cast<double>(lo);
    return sorted[lo] + t * (sorted[hi] - sorted[lo]);
}

}   // namespace

MeshQualityResult mesh_quality(const MeshProperties& mesh) {
    const auto start = std::chrono::steady_clock::now();
    if (mesh.elements.empty()) throw std::invalid_argument("mesh_quality: the mesh has no tets");
    for (std::size_t n = 0; n < mesh.nodes.size(); ++n)
        for (const double v : mesh.nodes[n])
            if (!std::isfinite(v))
                throw std::invalid_argument("mesh_quality: node " + std::to_string(n) + " has a non-finite coordinate");

    MeshQualityResult result;
    auto& info = result.info;
    info.n_nodes = mesh.nodes.size();
    info.n_elements = mesh.elements.size();
    result.mean_ratio.resize(mesh.elements.size());

    result.volume.resize(mesh.elements.size());
    result.diameter.resize(mesh.elements.size());

    constexpr int edges[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    double ratio_sum = 0;
    info.volume_min = info.h_min = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < mesh.elements.size(); ++k) {
        const auto& element = mesh.elements[k];
        std::array<std::array<double, 3>, 4> p{};
        for (int i = 0; i < 4; ++i) {
            const uint32_t node = element.node[i];
            if (node >= mesh.nodes.size())
                throw std::invalid_argument("mesh_quality: tet " + std::to_string(k) + " names node " + std::to_string(node) +
                                            ", but the mesh has " + std::to_string(mesh.nodes.size()));
            p[i] = mesh.nodes[node];
        }
        // h_K without overflow (hypot), then the tet scaled by 1 / h_K: its edges are at most 1,
        // so V^2 and the squared edge lengths neither overflow nor underflow.
        std::array<std::array<double, 3>, 6> edge{};
        double h = 0;
        for (int e = 0; e < 6; ++e) {
            for (int d = 0; d < 3; ++d) edge[e][d] = p[edges[e][1]][d] - p[edges[e][0]][d];
            h = std::max(h, std::hypot(edge[e][0], edge[e][1], edge[e][2]));
        }
        if (!(h > 0) || !std::isfinite(h))
            throw std::invalid_argument("mesh_quality: tet " + std::to_string(k) + " has a zero or non-finite edge length");
        double sum_l2 = 0;
        for (auto& e : edge) {
            for (double& v : e) v /= h;
            sum_l2 += e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        }
        const auto& a = edge[0];   // p1 - p0
        const auto& b = edge[1];   // p2 - p0
        const auto& c = edge[2];   // p3 - p0
        const double scaled_volume =
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
        const double volume = scaled_volume * h * h * h;
        if (!(scaled_volume > 0) || !(volume > 0) || !std::isfinite(volume))
            throw std::invalid_argument("mesh_quality: tet " + std::to_string(k) + " has volume " + std::to_string(volume) +
                                        " (must be positive and representable)");
        // Clamped to 1 against rounding on (nearly) regular tets.
        const double ratio = std::min(1.0, 12 * std::cbrt(9 * scaled_volume * scaled_volume) / sum_l2);
        result.mean_ratio[k] = ratio;
        result.volume[k] = volume;
        result.diameter[k] = h;
        ratio_sum += ratio;
        info.volume_min = std::min(info.volume_min, volume);
        info.volume_max = std::max(info.volume_max, volume);
        info.volume_total += volume;
        info.h_min = std::min(info.h_min, h);
        info.h_max = std::max(info.h_max, h);
    }
    if (!std::isfinite(info.volume_total)) throw std::overflow_error("mesh_quality: the total volume overflows");

    std::vector<double> sorted = result.mean_ratio;
    std::sort(sorted.begin(), sorted.end());
    info.mean_ratio_min = sorted.front();
    info.mean_ratio_p05 = percentile(sorted, 0.05);
    info.mean_ratio_median = percentile(sorted, 0.5);
    info.mean_ratio_mean = ratio_sum / static_cast<double>(sorted.size());
    info.time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}
