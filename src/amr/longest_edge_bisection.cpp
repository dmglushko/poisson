#include "amr/longest_edge_bisection.h"

#include "refinement_common.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

using namespace amr_detail;

namespace {

template<class LengthSquared>
std::pair<int, int> longest_edge(const std::array<uint32_t, 4>& nodes, LengthSquared length2) {
    int best = 0;
    double best_length = -1;
    uint64_t best_key = 0;
    for (int e = 0; e < 6; ++e) {
        const uint32_t a = nodes[tet_edges[e].first], b = nodes[tet_edges[e].second];
        const double length = length2(a, b);
        const uint64_t key = edge_key(a, b);
        if (length > best_length || (length == best_length && key < best_key)) {
            best = e;
            best_length = length;
            best_key = key;
        }
    }
    return tet_edges[best];
}

} // namespace

LongestEdgeBisection::LongestEdgeBisection() : LongestEdgeBisection(Settings{}) {}

LongestEdgeBisection::LongestEdgeBisection(Settings settings) : settings_(settings) {
    if (settings_.max_new_nodes == 0)
        throw std::invalid_argument("LongestEdgeBisection::Settings::max_new_nodes must be positive");
}

uint64_t LongestEdgeBisection::minimum_mark_growth(const MeshProperties& mesh, uint32_t marked,
                                                  const RefinementHistory&) const {
    if (marked >= mesh.elements.size()) return 0;
    if (mesh.neighbours.size() != mesh.elements.size()) return 1;
    const auto& nodes = mesh.elements[marked].node;
    const auto [i, j] = longest_edge(nodes, [&](uint32_t a, uint32_t b) {
        const auto& first = mesh.nodes.at(a);
        const auto& second = mesh.nodes.at(b);
        const auto dx = first[0] - second[0], dy = first[1] - second[1], dz = first[2] - second[2];
        return dx * dx + dy * dy + dz * dz;
    });
    const auto a = nodes[i], b = nodes[j];
    // All tets sharing this edge must split at least once. Walk their shared
    // faces to count a lower bound for the mark.
    std::vector<uint32_t> incident{marked};
    for (std::size_t k = 0; k < incident.size(); ++k) {
        const auto tet = incident[k];
        for (int face = 0; face < 4; ++face) {
            const auto opposite = mesh.elements[tet].node[face];
            if (opposite == a || opposite == b) continue;
            const auto neighbour = mesh.neighbours[tet][face];
            if (neighbour >= mesh.elements.size() || std::ranges::find(incident, neighbour) != incident.end())
                continue;
            const auto& other = mesh.elements[neighbour].node;
            if (std::ranges::find(other, a) != other.end() && std::ranges::find(other, b) != other.end())
                incident.push_back(neighbour);
        }
    }
    return incident.size();
}

RefinementResult LongestEdgeBisection::refine_marked(const MeshProperties& mesh, std::span<const uint32_t> marked,
                                                     const RefinementHistory& history) const {
    return std::move(*try_refine_marked(mesh, marked, history, std::numeric_limits<uint64_t>::max()));
}

std::optional<RefinementResult> LongestEdgeBisection::try_refine_marked(
    const MeshProperties& mesh, std::span<const uint32_t> marked, const RefinementHistory& history,
    uint64_t max_elements) const {
    if (marked.size() > max_elements - mesh.elements.size()) return std::nullopt;
    WorkMesh work(mesh, settings_.max_new_nodes, name() + " refiner");
    std::vector<WorkTet> tets = initial_tets(mesh);

    // The longest edge of a tet as local nodes: longest first, then the smaller node pair,
    // so every tet around an edge ranks it the same.
    const auto longest = [&](const WorkTet& t) {
        return longest_edge(t.node, [&](uint32_t a, uint32_t b) { return work.length2(a, b); });
    };
    const auto key_of = [](const WorkTet& t, std::pair<int, int> e) { return edge_key(t.node[e.first], t.node[e.second]); };

    std::unordered_set<uint64_t> marked_edges;
    std::vector<uint64_t> active;
    const auto mark = [&](uint64_t key) {
        if (marked_edges.insert(key).second) active.push_back(key);
    };

    for (uint32_t k : marked) mark(key_of(tets[k], longest(tets[k])));

    uint32_t passes = 0, bisections = 0;
    while (!active.empty()) {
        // Closure: a tet with a marked edge is bisected at its longest edge, so mark that too.
        const auto room = max_elements - tets.size();
        std::vector<std::array<int8_t, 2>> split(tets.size(), {-1, -1});
        std::vector<uint64_t> remaining;
        std::unordered_set<uint64_t> queued;
        const auto carry = [&](uint64_t key) {
            if (queued.insert(key).second) remaining.push_back(key);
        };
        uint64_t growth = 0;
        {
            const VertexIncidence incidence(tets, work.nodes.size());
            for (std::size_t i = 0; i < active.size(); ++i) {
                const auto key = active[i];
                bool survives = false;
                visit_edge_fan(incidence, tets, key, [&](uint32_t k) {
                    auto& [a, b] = split[k];
                    if (a < 0) {
                        if (++growth > room) return false;
                        const auto [first, second] = longest(tets[k]);
                        a = static_cast<int8_t>(first);
                        b = static_cast<int8_t>(second);
                    }
                    const auto split_key = key_of(tets[k], {a, b});
                    if (split_key != key) {
                        mark(split_key);
                        survives = true;
                    }
                    return true;
                });
                if (growth > room) return std::nullopt;
                if (survives) carry(key);
            }
        }
        std::vector<WorkTet> next;
        next.reserve(tets.size() + growth);
        const auto previous_nodes = work.nodes.size();
        // Preserve tet traversal order so midpoint IDs and tie-breaking match the
        // full-scan algorithm for any accepted untrimmed batch.
        for (std::size_t k = 0; k < tets.size(); ++k) {
            const auto& t = tets[k];
            const auto [a, b] = split[k];
            if (a < 0) {
                next.push_back(t);
                continue;
            }
            ChildTemplate first{vertex(0), vertex(1), vertex(2), vertex(3)};
            ChildTemplate second = first;
            first[b] = edge(a, b);    // the half at node a
            second[a] = edge(a, b);   // the half at node b
            const ChildTemplate children[] = {first, second};
            const auto midpoint = work.midpoint(t.node[a], t.node[b]);
            if (midpoint < previous_nodes) {
                // Another fan can introduce an old midpoint after an edge
                // at that midpoint has disappeared from the active mesh.
                for (const auto node : t.node) {
                    const auto key = edge_key(node, midpoint);
                    if (marked_edges.contains(key)) carry(key);
                }
            }
            work.subdivide(t, children, next);
        }
        tets.swap(next);
        active.swap(remaining);
        bisections += static_cast<uint32_t>(growth);
        ++passes;
    }

    RefinementResult result = output(work, tets);
    if (!history.family.empty())
        result.info.warnings.push_back("the history (green families of red-green refinement) was ignored");
    result.info.details["passes"] = passes;
    result.info.details["bisections"] = bisections;
    result.info.details["marked_edges"] = static_cast<double>(marked_edges.size());
    return result;
}

BudgetedRefinement LongestEdgeBisection::fit_marked(
    const MeshProperties& mesh, std::span<const uint32_t> marked, const RefinementHistory& history,
    uint64_t max_elements) const {
    auto room = max_elements - mesh.elements.size();
    const VertexIncidence incidence(mesh);
    std::vector<uint64_t> longest(mesh.elements.size());
    const auto longest_key = [&](uint32_t k) {
        auto& key = longest[k];
        if (key == 0) {
            const auto& nodes = mesh.elements[k].node;
            const auto [i, j] = longest_edge(nodes, [&](uint32_t a, uint32_t b) {
                const auto& p = mesh.nodes[a];
                const auto& q = mesh.nodes[b];
                const double x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2];
                return x * x + y * y + z * z;
            });
            key = edge_key(nodes[i], nodes[j]);
        }
        return key;
    };

    // Follow longer-edge dependencies on the input mesh. A terminal edge is
    // longest in every incident tet, so splitting it costs exactly its fan size.
    // Different terminal edges have disjoint fans and can be bisected together.
    std::unordered_set<uint64_t> visited;
    std::vector<uint64_t> pending;
    std::vector<uint32_t> selected;
    for (auto k : marked) {
        if (room == 0) break;
        pending.push_back(longest_key(k));
        while (!pending.empty() && room > 0) {
            const auto key = pending.back();
            pending.pop_back();
            if (!visited.insert(key).second) continue;
            const auto first_dependency = pending.size();
            uint64_t growth = 0;
            uint32_t representative = k;
            visit_edge_fan(incidence, mesh.elements, key, [&](uint32_t tet) {
                if (++growth > room) return false;
                const auto dependency = longest_key(tet);
                if (dependency != key) pending.push_back(dependency);
                representative = tet;
                return true;
            });
            if (growth > room) {
                pending.resize(first_dependency);
            } else if (pending.size() == first_dependency) {
                selected.push_back(representative);
                room -= growth;
            }
        }
    }
    if (selected.empty()) return {};
    std::ranges::sort(selected);
    auto step = try_refine_marked(mesh, selected, history, max_elements);
    if (!step) throw std::logic_error("Longest-edge terminal batch exceeded its incidence count");
    step->info.marked = static_cast<uint32_t>(selected.size());
    return {.step = std::move(step), .trials = 1};
}
