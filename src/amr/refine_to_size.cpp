#include "amr/refine_to_size.h"

#include "common/tet_diameter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <numeric>
#include <stdexcept>

namespace poisson::amr {

Parents identity_parents(const MeshProperties& mesh) {
    Parents parents;
    parents.elements.resize(mesh.elements.size());
    std::iota(parents.elements.begin(), parents.elements.end(), 0u);
    parents.nodes.resize(mesh.nodes.size());
    for (uint32_t i = 0; i < parents.nodes.size(); ++i) parents.nodes[i] = {i, i};
    return parents;
}

void append_parents(Parents& accumulated, Parents next) {
    if (next.nodes.size() < accumulated.nodes.size())
        throw std::runtime_error("Refinement removed input nodes");
    for (uint32_t& elem : next.elements) elem = accumulated.elements.at(elem);
    std::copy(accumulated.nodes.begin(), accumulated.nodes.end(), next.nodes.begin());
    accumulated = std::move(next);
}

namespace {

void mark_gradation(const MeshProperties& mesh, double gradation, std::vector<uint32_t>& marked) {
    if (mesh.neighbours.size() != mesh.elements.size())
        throw std::invalid_argument("Size refinement: mesh.neighbours size must match mesh.elements size");
    std::vector<double> diameter(mesh.elements.size());
    for (uint32_t k = 0; k < diameter.size(); ++k) diameter[k] = tet_diameter(mesh, k);
    for (uint32_t k = 0; k < diameter.size(); ++k) {
        const auto too_small = [&](uint32_t n) {
            return n != MeshProperties::no_neighbour && diameter[k] > gradation * diameter.at(n);
        };
        if (std::ranges::any_of(mesh.neighbours[k], too_small)) marked.push_back(k);
    }
}

} // namespace

SizeRefinementResult refine_to_size(const MeshProperties& input, const Refiner& refiner,
                                   const SizeRefinementSettings& settings, const SizeMarker& mark_oversize) {
    if (settings.gradation && !(std::isfinite(*settings.gradation) && *settings.gradation > 1.0))
        throw std::invalid_argument("refine_to_size: gradation must be finite and greater than one");
    if (settings.max_elements == 0) throw std::invalid_argument("refine_to_size: max_elements must be positive");
    if (!mark_oversize) throw std::invalid_argument("refine_to_size: mark_oversize must be callable");
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    SizeRefinementResult result;
    result.parents = identity_parents(input);
    RefinementHistory history;
    for (;;) {
        const auto& mesh = result.mesh ? *result.mesh : input;
        const auto mark_start = Clock::now();
        auto marked = mark_oversize(mesh, result.parents);
        if (settings.gradation) mark_gradation(mesh, *settings.gradation, marked);
        if (!settings.prioritize_marks) {
            std::ranges::sort(marked);
            marked.erase(std::unique(marked.begin(), marked.end()), marked.end());
        }
        result.info.marking_time += std::chrono::duration<double>(Clock::now() - mark_start).count();
        if (marked.empty()) break;
        if (settings.max_passes && result.info.passes == *settings.max_passes) {
            result.stop = SizeRefinementResult::Stop::pass_limit;
            break;
        }

        auto fitted = refiner.refine_up_to(mesh, marked, history, settings.max_elements);
        result.info.closure_trials += fitted.trials;
        auto& step = fitted.step;
        if (!step) {
            result.stop = SizeRefinementResult::Stop::element_limit;
            break;
        }
        if (settings.reopen_green_families) history = std::move(step->history);
        append_parents(result.parents, std::move(step->parents));
        result.mesh = std::move(step->mesh);
        auto& warnings = step->info.warnings;
        result.info.warnings.insert(result.info.warnings.end(), std::make_move_iterator(warnings.begin()),
                                    std::make_move_iterator(warnings.end()));
        ++result.info.passes;
    }
    result.info.time = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

} // namespace poisson::amr
