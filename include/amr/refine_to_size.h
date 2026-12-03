#pragma once

#include "amr/refiner.h"

#include <functional>

namespace poisson::amr {

Parents identity_parents(const MeshProperties& mesh);
void append_parents(Parents& accumulated, Parents next);

// Validated by refine_to_size (std::invalid_argument): gradation, when set, must be finite and
// greater than one, and max_elements must be positive.
struct SizeRefinementSettings {
    std::optional<double> gradation = std::nullopt;     // neighbouring diameter ratio; none: no gradation marks
    std::optional<uint64_t> max_passes = std::nullopt;  // none: until the size marks are met or the cap is hit
    uint64_t max_elements = 10'000'000;                 // hard cap on accepted passes
    bool reopen_green_families = false;                 // keep red-green history between passes
    bool prioritize_marks = false;  // preserve the marker's order when fitting the budget
};

struct SizeRefinementResult {
    enum class Stop { satisfied, pass_limit, element_limit };

    std::optional<MeshProperties> mesh;  // present when any pass was accepted
    Parents parents;
    Stop stop = Stop::satisfied;
    struct Info {
        double time = 0;
        double marking_time = 0;
        uint64_t passes = 0;
        uint64_t closure_trials = 0;
        std::vector<std::string> warnings;
    } info;
};

// Mark oversized elements on each successive mesh. The parent map always goes back to
// the input mesh. Add marks for face gradation and accept only passes within the budget.
// Throws std::invalid_argument for invalid settings or an empty `mark_oversize`.
using SizeMarker = std::function<std::vector<uint32_t>(const MeshProperties&, const Parents&)>;
SizeRefinementResult refine_to_size(const MeshProperties& input, const Refiner& refiner,
                                   const SizeRefinementSettings& settings, const SizeMarker& mark_oversize);

} // namespace poisson::amr
