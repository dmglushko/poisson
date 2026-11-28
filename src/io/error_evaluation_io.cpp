#include "io/error_evaluation_io.h"

#include "h5_common.h"

#include <cmath>
#include <sstream>

namespace poisson::io {

using namespace detail;

namespace {

constexpr const char* element_datasets[] = {
    "element_l2_squared",       "element_h1_squared",       "element_energy_squared", "element_l2_exact_squared",
    "element_h1_exact_squared", "element_energy_exact_squared", "element_measured_volume"};

std::vector<const std::vector<double>*> element_arrays(const ErrorFields& f) {
    return {&f.element_l2_squared,       &f.element_h1_squared,           &f.element_energy_squared,
            &f.element_l2_exact_squared, &f.element_h1_exact_squared,     &f.element_energy_exact_squared,
            &f.element_measured_volume};
}

// The scientific ranges of the format (see the header).
void validate(const fs::path& file, const ErrorFields& f) {
    if (!std::isfinite(f.exclusion_radius) || f.exclusion_radius < 0)
        fail(file, "exclusion_radius must be finite and >= 0");
    const std::size_t n = f.element_kind.size();
    const auto arrays = element_arrays(f);
    for (std::size_t a = 0; a < arrays.size(); ++a)
        if (arrays[a]->size() != n) fail(file, "error fields have inconsistent sizes ('" + std::string(element_datasets[a]) + "')");
    for (std::size_t k = 0; k < n; ++k) {
        const uint8_t kind = f.element_kind[k];
        if (kind > ErrorEvaluationResult::Metal)
            fail(file, "element_kind of tet " + std::to_string(k) + " is " + std::to_string(kind) + " (must be 0, 1 or 2)");
        for (std::size_t a = 0; a < arrays.size(); ++a) {
            const double v = (*arrays[a])[k];
            if (!std::isfinite(v) || v < 0)
                fail(file, std::string(element_datasets[a]) + " of tet " + std::to_string(k) + " must be finite and >= 0");
            if (kind != ErrorEvaluationResult::Measured && v != 0)
                fail(file, std::string(element_datasets[a]) + " of tet " + std::to_string(k) +
                               " must be 0 (the tet is not measured)");
        }
    }
    for (std::size_t i = 0; i < f.node_error.size(); ++i)
        if (std::isinf(f.node_error[i])) fail(file, "node_error of node " + std::to_string(i) + " is infinite");
}

void write_f64_attr(const fs::path& file, hid_t obj, const char* name, double value) {
    const H5Handle space(H5Screate(H5S_SCALAR), H5Sclose);
    const H5Handle attr(H5Acreate2(obj, name, H5T_IEEE_F64LE, space.id, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
    const double clean = canonicalize_scalar(value);
    if (space.id < 0 || attr.id < 0 || H5Awrite(attr.id, H5T_NATIVE_DOUBLE, &clean) < 0)
        fail(file, "failed to write attribute '" + std::string(name) + "'");
}

double read_f64_attr(const fs::path& file, hid_t obj, const char* name) {
    if (H5Aexists(obj, name) <= 0) fail(file, "missing attribute '" + std::string(name) + "'");
    const H5Handle attr(H5Aopen(obj, name, H5P_DEFAULT), H5Aclose);
    const H5Handle type(H5Aget_type(attr.id), H5Tclose);
    const H5Handle space(H5Aget_space(attr.id), H5Sclose);
    if (attr.id < 0 || type.id < 0 || space.id < 0) fail(file, "cannot inspect attribute '" + std::string(name) + "'");
    if (H5Sget_simple_extent_type(space.id) != H5S_SCALAR) fail(file, "attribute '" + std::string(name) + "' must be a scalar");
    if (H5Tequal(type.id, H5T_IEEE_F64LE) <= 0)
        fail(file, "attribute '" + std::string(name) + "' must have type float64 (IEEE_F64LE)");
    double value = 0;
    if (H5Aread(attr.id, H5T_NATIVE_DOUBLE, &value) < 0) fail(file, "failed to read attribute '" + std::string(name) + "'");
    return value;
}

}   // namespace

void write_error_fields(const fs::path& file, const ErrorEvaluationResult& result) {
    ErrorFields f{result.exclusion_radius,       result.element_l2_squared,       result.element_h1_squared,
                  result.element_energy_squared, result.element_l2_exact_squared, result.element_h1_exact_squared,
                  result.element_energy_exact_squared, result.element_measured_volume, result.element_kind,
                  result.node_error};
    validate(file, f);
    H5Handle h5 = create_deterministic_h5(file);
    write_schema_header(file, h5.id, "ErrorFields");
    write_f64_attr(file, h5.id, "exclusion_radius", f.exclusion_radius);
    const auto arrays = element_arrays(f);
    for (std::size_t a = 0; a < arrays.size(); ++a) write_dataset_1d(file, h5.id, element_datasets[a], *arrays[a]);
    write_dataset_1d(file, h5.id, "element_kind", f.element_kind);
    write_dataset_1d(file, h5.id, "node_error", f.node_error);
    h5.close_file_checked(file);
}

ErrorFields read_error_fields(const fs::path& file) {
    const H5Handle h5 = open_readonly_h5(file);
    verify_schema_header(file, h5.id, "ErrorFields");
    ErrorFields f;
    f.exclusion_radius = read_f64_attr(file, h5.id, "exclusion_radius");
    std::vector<double>* targets[] = {&f.element_l2_squared,       &f.element_h1_squared,
                                      &f.element_energy_squared,   &f.element_l2_exact_squared,
                                      &f.element_h1_exact_squared, &f.element_energy_exact_squared,
                                      &f.element_measured_volume};
    for (std::size_t a = 0; a < std::size(targets); ++a) *targets[a] = read_dataset_1d<double>(file, h5.id, element_datasets[a]);
    f.element_kind = read_dataset_1d<uint8_t>(file, h5.id, "element_kind");
    f.node_error = read_dataset_1d<double>(file, h5.id, "node_error");
    validate(file, f);
    return f;
}

void write_info_json(const fs::path& file, double exclusion_radius, const ErrorEvaluationResult::Info& info) {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"type\": \"ErrorEvaluationResult::Info\",\n"
        << "  \"exclusion_radius\": " << format_double(exclusion_radius) << ",\n"
        << "  \"time\": " << format_double(info.time) << ",\n"
        << "  \"l2_error\": " << format_double(info.l2_error) << ",\n"
        << "  \"h1_error\": " << format_double(info.h1_error) << ",\n"
        << "  \"energy_error\": " << format_double(info.energy_error) << ",\n"
        << "  \"l2_exact\": " << format_double(info.l2_exact) << ",\n"
        << "  \"h1_exact\": " << format_double(info.h1_exact) << ",\n"
        << "  \"energy_exact\": " << format_double(info.energy_exact) << ",\n"
        << "  \"max_error\": " << format_double(info.max_error) << ",\n"
        << "  \"metal_potential_error\": " << format_double(info.metal_potential_error) << ",\n"
        << "  \"measured_volume\": " << format_double(info.measured_volume) << ",\n"
        << "  \"excluded_elements\": " << info.excluded_elements << ",\n"
        << "  \"metal_elements\": " << info.metal_elements << ",\n"
        << "  \"skipped_points\": " << info.skipped_points << ",\n"
        << "  \"warnings\": " << format_warnings(info.warnings) << "\n"
        << "}\n";
    write_text_file(file, oss.str());
}

}   // namespace poisson::io
