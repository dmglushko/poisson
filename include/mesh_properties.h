#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

// The mesh and everything attached to it. Vectors linked by index: an element stores only
// node indices and a material index; coordinates, materials and boundary conditions are
// looked up in the other vectors.
struct MeshProperties {
    struct Element {                              // volume element (tet)
        std::array<uint32_t, 4> node;             // indices into nodes
        uint16_t material;                        // index into materials
    };

    struct BoundaryElement {                      // surface element (triangle)
        std::array<uint32_t, 3> node;             // indices into nodes
        uint16_t boundary_condition;              // index into boundary_conditions
    };

    // What a ray-tracing surface does to an electron that reaches it (Nebula's special
    // materials). Applies from both sides of the face.
    enum class SurfaceTag : uint8_t {
        Mirror,                                   // reflect specularly
        Terminator,                               // stop tracking the electron
        Detector,                                 // record the electron as detected
        DetectorLt50,                             // detect if its energy is below 50 eV
        DetectorGe50,                             // detect if its energy is 50 eV or more
    };

    struct TaggedFace {                           // ray-tracing surface triangle (outer or interior face)
        std::array<uint32_t, 3> node;             // indices into nodes; order as in the mesh file
        SurfaceTag tag;
    };

    enum class BcType { Dirichlet, Neumann, Robin };
    struct BoundaryCondition {
        BcType type;
        double value;                             // Dirichlet: u [V]; Neumann and Robin: g [V/nm]
        std::optional<double> alpha;              // Robin only [1/nm]: eps_r * du/dn + alpha * u = g
    };

    struct Material {
        std::string name;                         // e.g. "silicondioxide"
        double eps_r = 1;                         // relative permittivity
        double screening_length = 0;              // nm; 0 = no screening, else c = eps_r / screening_length^2
        bool is_metal = false;                    // conductor: one potential everywhere inside
        std::optional<double> voltage;            // prescribed potential [V]; empty if not prescribed
    };

    struct TrappedCharge {
        std::array<double, 3> position;           // x, y, z in nm
        int32_t               value;              // in elementary charges: +1 hole, -1 electron
    };

    // neighbours entry for a face on the outside of the mesh.
    static constexpr uint32_t no_neighbour = std::numeric_limits<uint32_t>::max();
    static constexpr std::array<uint32_t, 4> no_neighbours{no_neighbour, no_neighbour, no_neighbour, no_neighbour};

    std::vector<std::array<double, 3>> nodes;               // nodes[id] = {x, y, z} in nm
    std::vector<Element>               elements;
    // Outer faces with an explicit boundary condition only; unlisted outer faces are
    // natural homogeneous Neumann (g = 0, alpha = 0).
    std::vector<BoundaryElement>       boundary_elements;
    // Ray-tracing surfaces: faces of one tet (outer) or two tets (interior), each listed
    // once. Only for ray tracing; the electrostatic stages ignore them. A face may also be in
    // boundary_elements.
    std::vector<TaggedFace>            tagged_faces;
    std::vector<BoundaryCondition>     boundary_conditions;
    std::vector<Material>              materials;
    std::vector<TrappedCharge>         charges;             // all trapped charges; grows after every batch
    bool                               screened = true;     // true: solve screened Poisson (-div(eps_r grad u) + c u = f); false: unscreened (c = 0)

    // The tets around each tet. neighbours[e][i] is the tet on the other side of the face
    // opposite node i of element e, or no_neighbour if that face is on the outside of the
    // mesh. Same index as elements; always filled (by the Importer and every refiner).
    std::vector<std::array<uint32_t, 4>> neighbours;
};
