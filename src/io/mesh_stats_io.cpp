#include "io/mesh_stats_io.h"

#include "h5_common.h"

#include <cmath>
#include <sstream>

namespace poisson::io {

using namespace detail;

namespace {

void validate(const fs::path& file, const std::vector<double>& mean_ratio, const std::vector<double>& volume,
              const std::vector<double>& diameter) {
    const std::size_t n = mean_ratio.size();
    if (volume.size() != n || diameter.size() != n) fail(file, "mesh quality fields have inconsistent sizes");
    for (std::size_t k = 0; k < n; ++k) {
        if (!(mean_ratio[k] > 0 && mean_ratio[k] <= 1))
            fail(file, "mean_ratio of tet " + std::to_string(k) + " must be in (0, 1]");
        if (!(volume[k] > 0) || !std::isfinite(volume[k]))
            fail(file, "volume of tet " + std::to_string(k) + " must be finite and positive");
        if (!(diameter[k] > 0) || !std::isfinite(diameter[k]))
            fail(file, "diameter of tet " + std::to_string(k) + " must be finite and positive");
    }
}

}   // namespace

void write_mesh_quality(const fs::path& file, const MeshQualityResult& result) {
    validate(file, result.mean_ratio, result.volume, result.diameter);
    H5Handle h5 = create_deterministic_h5(file);
    write_schema_header(file, h5.id, "MeshQuality");
    write_dataset_1d(file, h5.id, "mean_ratio", result.mean_ratio);
    write_dataset_1d(file, h5.id, "volume", result.volume);
    write_dataset_1d(file, h5.id, "diameter", result.diameter);
    h5.close_file_checked(file);
}

MeshQualityFields read_mesh_quality(const fs::path& file) {
    const H5Handle h5 = open_readonly_h5(file);
    verify_schema_header(file, h5.id, "MeshQuality");
    MeshQualityFields f;
    f.mean_ratio = read_dataset_1d<double>(file, h5.id, "mean_ratio");
    f.volume = read_dataset_1d<double>(file, h5.id, "volume");
    f.diameter = read_dataset_1d<double>(file, h5.id, "diameter");
    validate(file, f.mean_ratio, f.volume, f.diameter);
    return f;
}

void write_info_json(const fs::path& file, const MeshQualityResult::Info& info) {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"type\": \"MeshQualityResult::Info\",\n"
        << "  \"time\": " << format_double(info.time) << ",\n"
        << "  \"n_nodes\": " << info.n_nodes << ",\n"
        << "  \"n_elements\": " << info.n_elements << ",\n"
        << "  \"mean_ratio_min\": " << format_double(info.mean_ratio_min) << ",\n"
        << "  \"mean_ratio_p05\": " << format_double(info.mean_ratio_p05) << ",\n"
        << "  \"mean_ratio_median\": " << format_double(info.mean_ratio_median) << ",\n"
        << "  \"mean_ratio_mean\": " << format_double(info.mean_ratio_mean) << ",\n"
        << "  \"volume_min\": " << format_double(info.volume_min) << ",\n"
        << "  \"volume_max\": " << format_double(info.volume_max) << ",\n"
        << "  \"volume_total\": " << format_double(info.volume_total) << ",\n"
        << "  \"h_min\": " << format_double(info.h_min) << ",\n"
        << "  \"h_max\": " << format_double(info.h_max) << ",\n"
        << "  \"warnings\": " << format_warnings(info.warnings) << "\n"
        << "}\n";
    write_text_file(file, oss.str());
}

}   // namespace poisson::io
