#pragma once

#include "verification/error_evaluator.h"

#include <cstdint>
#include <filesystem>
#include <vector>

// Deterministic HDF5 serialization and JSON Info sidecar I/O for ErrorEvaluationResult
// (poisson_diff). Its own translation unit, so poisson_case does not link it.
namespace poisson::io {

// The outputs of an ErrorEvaluationResult (schema ErrorFields), self-contained: every
// summary in ErrorEvaluationResult::Info is a sum or maximum over them.
//   attribute /exclusion_radius            float64, nm, finite and >= 0
//   /element_l2_squared, /element_h1_squared, /element_energy_squared,
//   /element_l2_exact_squared, /element_h1_exact_squared, /element_energy_exact_squared,
//   /element_measured_volume               float64 per tet, finite and >= 0 (0 unless measured)
//   /element_kind                          uint8 per tet: 0 measured, 1 excluded, 2 metal
//   /node_error                            float64 per node, finite, or NaN where not measured
// Writing and reading reject values outside those ranges and inconsistent sizes.
struct ErrorFields {
    double               exclusion_radius = 0;
    std::vector<double>  element_l2_squared;
    std::vector<double>  element_h1_squared;
    std::vector<double>  element_energy_squared;
    std::vector<double>  element_l2_exact_squared;
    std::vector<double>  element_h1_exact_squared;
    std::vector<double>  element_energy_exact_squared;
    std::vector<double>  element_measured_volume;
    std::vector<uint8_t> element_kind;
    std::vector<double>  node_error;
};

void write_error_fields(const std::filesystem::path& file, const ErrorEvaluationResult& result);
ErrorFields read_error_fields(const std::filesystem::path& file);

// The Info, with the exclusion radius (an output, also in the .h5) next to it, as
// poisson_adapt puts its status next to its Info.
void write_info_json(const std::filesystem::path& file, double exclusion_radius, const ErrorEvaluationResult::Info& info);

}   // namespace poisson::io
