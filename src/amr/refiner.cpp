// The shared part of every refiner: Refiner::refine.

#include "amr/refiner.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

void sort_marks(std::vector<uint32_t>& marked) {
    std::ranges::sort(marked);
    marked.erase(std::unique(marked.begin(), marked.end()), marked.end());
}

} // namespace

void Refiner::validate(const MeshProperties& mesh, std::span<const uint32_t> marked,
                       const RefinementHistory& history) const {
    const std::string who = name() + " refiner";

    for (std::size_t k = 0; k < mesh.elements.size(); ++k) {
        for (uint32_t node : mesh.elements[k].node)
            if (node >= mesh.nodes.size())
                throw std::invalid_argument(who + ": tet " + std::to_string(k) + " has node " + std::to_string(node) +
                                            ", but the mesh has " + std::to_string(mesh.nodes.size()) + " nodes");
        if (mesh.elements[k].material >= mesh.materials.size())
            throw std::invalid_argument(who + ": tet " + std::to_string(k) + " has material " +
                                        std::to_string(mesh.elements[k].material) + ", but the mesh has " +
                                        std::to_string(mesh.materials.size()) + " materials");
    }
    for (std::size_t b = 0; b < mesh.boundary_elements.size(); ++b) {
        for (uint32_t node : mesh.boundary_elements[b].node)
            if (node >= mesh.nodes.size())
                throw std::invalid_argument(who + ": boundary element " + std::to_string(b) + " has node " +
                                            std::to_string(node) + ", but the mesh has " +
                                            std::to_string(mesh.nodes.size()) + " nodes");
        if (mesh.boundary_elements[b].boundary_condition >= mesh.boundary_conditions.size())
            throw std::invalid_argument(who + ": boundary element " + std::to_string(b) + " has boundary condition " +
                                        std::to_string(mesh.boundary_elements[b].boundary_condition) +
                                        ", but the mesh has " + std::to_string(mesh.boundary_conditions.size()));
    }
    for (std::size_t f = 0; f < mesh.tagged_faces.size(); ++f)
        for (uint32_t node : mesh.tagged_faces[f].node)
            if (node >= mesh.nodes.size())
                throw std::invalid_argument(who + ": tagged face " + std::to_string(f) + " has node " +
                                            std::to_string(node) + ", but the mesh has " +
                                            std::to_string(mesh.nodes.size()) + " nodes");
    for (uint32_t k : marked)
        if (k >= mesh.elements.size())
            throw std::invalid_argument(who + ": marked tet " + std::to_string(k) + " is out of range (" +
                                        std::to_string(mesh.elements.size()) + " tets)");
    if (history.family.empty()) {
        if (!history.families.empty())
            throw std::invalid_argument(who + ": the history has " + std::to_string(history.families.size()) +
                                        " green families, but no per-tet family assignments");
    } else {
        if (history.family.size() != mesh.elements.size())
            throw std::invalid_argument(who + ": the history has " + std::to_string(history.family.size()) +
                                        " entries for " + std::to_string(mesh.elements.size()) + " tets");
        for (const auto& family : history.family)
            if (family && *family >= history.families.size())
                throw std::invalid_argument(who + ": the history names green family " + std::to_string(*family) +
                                            " of " + std::to_string(history.families.size()));
        for (const auto& family : history.families) {
            for (uint32_t node : family.parent)
                if (node >= mesh.nodes.size()) throw std::invalid_argument(who + ": the history names a node out of range");
            for (const auto& m : family.midpoint)
                if (m && *m >= mesh.nodes.size()) throw std::invalid_argument(who + ": the history names a node out of range");
        }
    }
}

RefinementResult Refiner::refine(const MeshProperties& mesh, std::span<const uint32_t> marked,
                                 const RefinementHistory& history) const {
    const auto start = Clock::now();
    validate(mesh, marked, history);
    std::vector<uint32_t> sorted(marked.begin(), marked.end());
    sort_marks(sorted);

    RefinementResult result;
    if (sorted.empty()) {
        result.mesh = mesh;
        result.parents.elements.resize(mesh.elements.size());
        for (uint32_t k = 0; k < mesh.elements.size(); ++k) result.parents.elements[k] = k;
        result.parents.nodes.resize(mesh.nodes.size());
        for (uint32_t i = 0; i < mesh.nodes.size(); ++i) result.parents.nodes[i] = {i, i};
        result.history = history;
    } else {
        result = refine_marked(mesh, sorted, history);
    }

    summarize(mesh, sorted.size(), result);
    result.info.time = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

void Refiner::summarize(const MeshProperties& mesh, std::size_t marks, RefinementResult& result) const {
    // Input tets that were subdivided: those that are not the only descendant of themselves.
    std::vector<uint32_t> descendants(mesh.elements.size(), 0);
    for (uint32_t parent : result.parents.elements) ++descendants[parent];
    uint32_t refined = 0;
    for (uint32_t d : descendants)
        if (d != 1) ++refined;

    result.info.refiner = name();
    result.info.marked = static_cast<uint32_t>(marks);
    result.info.refined_elements = refined;
    result.info.elements_before = static_cast<uint32_t>(mesh.elements.size());
    result.info.elements_after = static_cast<uint32_t>(result.mesh.elements.size());
    result.info.nodes_before = static_cast<uint32_t>(mesh.nodes.size());
    result.info.nodes_after = static_cast<uint32_t>(result.mesh.nodes.size());
}

BudgetedRefinement Refiner::refine_up_to(const MeshProperties& mesh, std::span<const uint32_t> marked,
                                        const RefinementHistory& history, uint64_t max_elements) const {
    const auto start = Clock::now();
    validate(mesh, marked, history);
    if (marked.empty()) return {};
    if (mesh.elements.size() >= max_elements) return {.step = {}, .limited = true};

    std::vector<uint32_t> sorted(marked.begin(), marked.end());
    sort_marks(sorted);
    BudgetedRefinement result{.step = try_refine_marked(mesh, sorted, history, max_elements), .trials = 1};
    if (!result.step) {
        std::vector<uint32_t> unique;
        if (sorted.size() != marked.size()) {
            std::vector<char> seen(mesh.elements.size());
            unique.reserve(sorted.size());
            for (auto k : marked)
                if (!std::exchange(seen[k], 1)) unique.push_back(k);
            marked = unique;
        }
        result = fit_marked(mesh, marked, history, max_elements);
        result.limited = true;
        ++result.trials;
    } else {
        result.step->info.marked = static_cast<uint32_t>(sorted.size());
    }
    if (result.step) {
        if (result.step->mesh.elements.size() > max_elements)
            throw std::logic_error("Budgeted refinement returned a mesh over its element cap");
        summarize(mesh, result.step->info.marked, *result.step);
        result.step->info.time = std::chrono::duration<double>(Clock::now() - start).count();
    }
    return result;
}

std::optional<RefinementResult> Refiner::try_refine_marked(const MeshProperties& mesh,
                                                         std::span<const uint32_t> marked,
                                                         const RefinementHistory& history, uint64_t max_elements) const {
    auto step = refine_marked(mesh, marked, history);
    if (step.mesh.elements.size() > max_elements) return std::nullopt;
    return step;
}

BudgetedRefinement Refiner::fit_marked(const MeshProperties& mesh, std::span<const uint32_t> marked,
                                      const RefinementHistory& history, uint64_t max_elements) const {
    std::vector<uint32_t> eligible;
    const auto room = max_elements - mesh.elements.size();
    for (auto k : marked)
        if (minimum_mark_growth(mesh, k, history) <= room) eligible.push_back(k);

    BudgetedRefinement result;
    // History can make closure expensive and the count can jump in large increments.
    // Bound the search over a pass, keeping the largest feasible result seen.
    constexpr uint64_t trial_limit = 24;
    const auto probe = [&](std::span<const uint32_t> batch) {
        std::vector<uint32_t> sorted(batch.begin(), batch.end());
        sort_marks(sorted);
        ++result.trials;
        auto step = try_refine_marked(mesh, sorted, history, max_elements);
        if (!step) return false;
        if (!result.step || step->mesh.elements.size() > result.step->mesh.elements.size()) {
            step->info.marked = static_cast<uint32_t>(sorted.size());
            result.step = std::move(step);
        }
        return true;
    };
    auto remaining = std::span<const uint32_t>(eligible);
    while (!remaining.empty() && result.trials < trial_limit) {
        std::size_t low = 0;
        std::size_t high = remaining.size();
        while (low < high && result.trials < trial_limit) {
            const auto count = std::midpoint(high, low);
            if (probe(remaining.first(count))) {
                low = count;
                if (result.step->mesh.elements.size() == max_elements) return result;
            } else {
                high = count - 1;
            }
        }
        if (low != 0) break;
        remaining = remaining.subspan(1);
    }
    return result;
}
