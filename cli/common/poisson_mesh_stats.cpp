// poisson_mesh_stats: shape and size statistics of a mesh (mesh_quality, include/common/mesh_quality.h).
//
//   poisson_mesh_stats --mesh <mesh.h5> --out <mesh_quality.h5> [--info-out <info.json>]
//
// mesh_quality.h5 holds the per-tet mean ratio, volume and diameter; their summary (min, p05,
// median, mean, volumes, h_min, h_max) is in the info.

#include "cli/common/stage_cli.h"

#include "common/mesh_quality.h"
#include "io/mesh_io.h"
#include "io/mesh_stats_io.h"

#include <cstdlib>

namespace {

namespace fs = std::filesystem;

void print_usage(std::ostream& out) {
    out << "Usage:\n"
        << "  poisson_mesh_stats --mesh <mesh.h5> --out <mesh_quality.h5> [--info-out <info.json>]\n";
}

}   // namespace

int main(int argc, char** argv) {
    using namespace poisson::cli;
    try {
        const auto flags = parse_flags(argc, argv, {"--mesh", "--out", "--info-out"});
        if (flags.contains("--help")) {
            print_usage(std::cout);
            return EXIT_SUCCESS;
        }
        for (const char* flag : {"--mesh", "--out"})
            if (!flags.contains(flag)) {
                std::cerr << "error: " << flag << " is required\n";
                print_usage(std::cerr);
                return EXIT_FAILURE;
            }
        std::vector<std::pair<std::string, fs::path>> outputs{{"--out", flags.at("--out")}};
        if (flags.contains("--info-out")) outputs.emplace_back("--info-out", flags.at("--info-out"));
        reject_aliasing({flags.at("--mesh")}, outputs);

        const MeshProperties mesh = poisson::io::read_mesh_properties(flags.at("--mesh"));
        const MeshQualityResult result = mesh_quality(mesh);

        StagedOutputs staged;
        staged.add(flags.at("--out"), "out", [&](const fs::path& p) { poisson::io::write_mesh_quality(p, result); });
        if (flags.contains("--info-out"))
            staged.add(flags.at("--info-out"), "info", [&](const fs::path& p) { poisson::io::write_info_json(p, result.info); });
        staged.publish();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
