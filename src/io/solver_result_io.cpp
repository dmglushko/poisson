#include "h5_common.h"
#include "io/solver_result_io.h"

#include <sstream>

namespace poisson::io {

using namespace detail;

void write_solver_result(const fs::path& file, const SolverResult& result) {
    H5Handle h5 = create_deterministic_h5(file);
    write_schema_header(file, h5.id, "SolverResult");
    write_u32_attr(file, h5.id, "converged", result.converged ? 1u : 0u);
    write_dataset_1d(file, h5.id, "x", result.x);
    h5.close_file_checked(file);
}

SolverResult read_solver_result(const fs::path& file) {
    const H5Handle h5 = open_readonly_h5(file);
    verify_schema_header(file, h5.id, "SolverResult");
    SolverResult result;
    result.x = read_dataset_1d<double>(file, h5.id, "x");
    const htri_t has_converged = H5Aexists(h5.id, "converged");
    if (has_converged < 0) fail(file, "could not check attribute 'converged'");
    if (has_converged > 0) {
        const uint32_t converged = read_u32_attr(file, h5.id, "converged");
        if (converged > 1u) fail(file, "attribute 'converged' must be 0 or 1");
        result.converged = converged != 0u;
    } else {
        result.info.warnings.emplace_back(file.string() +
            ": SolverResult has no 'converged' attribute (older artifact). Assuming convergence.");
    }
    return result;
}

void write_info_json(const fs::path& file, const SolverResult::Info& info) {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"type\": \"SolverResult::Info\",\n"
        << "  \"time\": " << format_double(info.time) << ",\n"
        << "  \"iterations\": " << info.iterations << ",\n"
        << "  \"residual\": " << format_double(info.residual) << ",\n"
        << "  \"warnings\": " << format_warnings(info.warnings) << "\n"
        << "}\n";
    write_text_file(file, oss.str());
}

}   // namespace poisson::io
