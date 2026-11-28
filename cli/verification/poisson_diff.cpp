// poisson_diff: the error of a nodal field against the exact solution of a verification
// case, on the field's own mesh (ErrorEvaluator, include/verification/error_evaluator.h).
//
//   poisson_diff --mesh <mesh.h5> --solution <nodal_field.h5> --config <diff.json>
//                --out <errors.h5> [--info-out <info.json>]
//
// diff.json: {"case": {"name": ..., "params": {...}}, "exclusion_radius": r (nm, >= 0,
// optional; default the case's default_exclusion_radius), "quadrature_degree": 4 (optional),
// "check_mesh": true (optional)}. With check_mesh, a mesh that does not match the case is an
// error. errors.h5 holds every output (per-tet squared error and exact norms, measured volume
// and kind, per-node error, the exclusion radius); the info has their summaries.

#include "case_config.h"
#include "verification_cli.h"

#include "io/amr_io.h"
#include "io/error_evaluation_io.h"
#include "io/mesh_io.h"
#include "verification/error_evaluator.h"

#include <cstdlib>

namespace {

namespace fs = std::filesystem;

void print_usage(std::ostream& out) {
    out << "Usage:\n"
        << "  poisson_diff --mesh <mesh.h5> --solution <nodal_field.h5> --config <diff.json>\n"
        << "               --out <errors.h5> [--info-out <info.json>]\n";
}

}   // namespace

int main(int argc, char** argv) {
    using namespace poisson::cli;
    try {
        const auto flags = parse_flags(argc, argv, {"--mesh", "--solution", "--config", "--out", "--info-out"});
        if (flags.contains("--help")) {
            print_usage(std::cout);
            return EXIT_SUCCESS;
        }
        for (const char* flag : {"--mesh", "--solution", "--config", "--out"})
            if (!flags.contains(flag)) {
                std::cerr << "error: " << flag << " is required\n";
                print_usage(std::cerr);
                return EXIT_FAILURE;
            }
        std::vector<std::pair<std::string, fs::path>> outputs{{"--out", flags.at("--out")}};
        if (flags.contains("--info-out")) outputs.emplace_back("--info-out", flags.at("--info-out"));
        reject_aliasing({flags.at("--mesh"), flags.at("--solution"), flags.at("--config")}, outputs);

        const JsonValue root = parse_json_file(flags.at("--config"));
        const Object& cfg = root.as_object("config");
        reject_unknown(cfg, {"case", "exclusion_radius", "quadrature_degree", "check_mesh"}, "config");
        const auto c = make_case(require(cfg, "case", "config"));
        ErrorEvaluator::Settings settings;
        if (const JsonValue* v = find(cfg, "exclusion_radius")) {
            settings.exclusion_radius = v->as_double("config.exclusion_radius");
            if (!(settings.exclusion_radius >= 0)) throw std::runtime_error("config.exclusion_radius must not be negative");
        }
        if (const JsonValue* v = find(cfg, "quadrature_degree")) settings.quadrature_degree = v->as_int("config.quadrature_degree");
        settings.check_mesh = bool_or(cfg, "check_mesh", settings.check_mesh, "config");
        const ErrorEvaluator evaluator(settings);

        const MeshProperties mesh = poisson::io::read_mesh_properties(flags.at("--mesh"));
        const poisson::io::NodalField solution = poisson::io::read_nodal_field(flags.at("--solution"));
        const P1NodalField field(mesh, solution.u);
        const ErrorEvaluationResult result = evaluator.evaluate(field, *c);

        StagedOutputs staged;
        staged.add(flags.at("--out"), "out", [&](const fs::path& p) { poisson::io::write_error_fields(p, result); });
        if (flags.contains("--info-out"))
            staged.add(flags.at("--info-out"), "info", [&](const fs::path& p) { poisson::io::write_info_json(p, result.exclusion_radius, result.info); });
        staged.publish();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
