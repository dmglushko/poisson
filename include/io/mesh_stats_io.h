#pragma once

#include "common/mesh_quality.h"

#include <filesystem>
#include <vector>

// Deterministic HDF5 serialization and JSON Info sidecar I/O for MeshQualityResult
// (poisson_mesh_stats). Its own translation unit, so only the binaries that call it link it.
namespace poisson::io {

// The outputs of a MeshQualityResult (schema MeshQuality), one float64 entry per tet each:
// /mean_ratio in (0, 1], /volume (nm^3) and /diameter (h_K, nm), both finite and positive.
// Every summary in MeshQualityResult::Info except time and the counts is derived from them.
// Writing and reading reject values outside those ranges and inconsistent sizes.
struct MeshQualityFields {
    std::vector<double> mean_ratio;
    std::vector<double> volume;
    std::vector<double> diameter;
};

void write_mesh_quality(const std::filesystem::path& file, const MeshQualityResult& result);
MeshQualityFields read_mesh_quality(const std::filesystem::path& file);

void write_info_json(const std::filesystem::path& file, const MeshQualityResult::Info& info);

}   // namespace poisson::io
