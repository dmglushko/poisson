# Importer

Reads the input files and returns `MeshImportResult { mesh, info }` and
`FreeChargesImportResult { charges, info }` (`include/importer/importer.h`,
`src/importer/importer.cpp`).

## Interface

```cpp
struct MeshImportResult {
    struct Info {
        double                   time = 0;            // total, in seconds
        double                   time_read = 0;       // reading the .msh
        double                   time_geometry = 0;   // checking the geometry
        std::vector<std::string> warnings;            // e.g. a volume without a material file
    };

    MeshProperties mesh;
    Info           info;
};

struct FreeChargesImportResult {
    struct Info {
        double                   time = 0;            // total, in seconds
        std::vector<std::string> warnings;
    };

    FreeCharges charges;
    Info        info;
};

class Importer {
public:
    struct Settings {
        bool screened = true;   // copied into MeshProperties::screened
    };

    Importer() = default;
    explicit Importer(Settings settings);

    MeshImportResult import_mesh(const std::filesystem::path& mesh_file,
                                 const std::vector<std::filesystem::path>& material_files = {},
                                 const std::optional<std::filesystem::path>& charges_file = std::nullopt) const;

    FreeChargesImportResult import_free_charges(const std::filesystem::path& primaries_file) const;
};
```

## Input formats

| Input | Goes into |
|---|---|
| `.msh` / `.msh2` (Gmsh 2.2 ASCII) | `nodes`, `elements`, `boundary_elements`, `tagged_faces`, `neighbours` |
| surface names in the mesh file | `boundary_conditions` and the tags of `tagged_faces`, see below |
| volume names in the mesh file | `materials`; a voltage in the name (`"silicon 5V"`, `"metal 1.5e-3V"`) gives `voltage` |
| material `.yaml` | for the material with the same name: `eps_r` (`dielectric: epsilon_r`), `screening_length` (`dielectric: screening_length`, a number in nm or with a unit `nm`, `m`, `um`, `A`), and `is_metal` (`band_structure: model: metal`). One file may hold several materials, each a YAML document started by a `---` line |
| material `.mat` (Nebula, HDF5) | the same from the properties `epsilon_r` and `conductor_type`; `screening_length` from a property of that name (assumed, not in Nebula's format) |
| `.cha` | `MeshProperties::charges` |
| `.pri` | `FreeCharges::electrons` |

Surface names give the boundary condition, with the convention
$\varepsilon_r \partial_n u + \alpha u = g$ of `MeshProperties`:

| Name | Condition |
|---|---|
| `"<u>V"`, e.g. `"0V"`, `"-1.5V"` | Dirichlet, `value` = u [V] |
| `"D<g>"`, e.g. `"D0"` | Neumann, `value` = g [V/nm] |
| `"R<alpha>"`, e.g. `"R0.5"` | Robin with g = 0, `alpha` [1/nm] |
| `"R<alpha>,<g>"`, e.g. `"R0.5,0.1"` | Robin, `alpha` [1/nm] and `value` = g [V/nm] |

A negative `alpha` is an error; `alpha = 0` (the same as Neumann) is a warning.

A surface name may instead, or as well, carry a ray-tracing tag, named after Nebula's special
materials. Its triangles go into `tagged_faces`:

| Word | `SurfaceTag` | Effect in ray tracing |
|---|---|---|
| `mirror` | `Mirror` | reflect specularly |
| `terminator` | `Terminator` | stop tracking the electron |
| `detector` | `Detector` | record the electron as detected |
| `detector_lt50` | `DetectorLt50` | detect if its energy is below 50 eV |
| `detector_ge50` | `DetectorGe50` | detect if its energy is 50 eV or more |

A surface name is one or two words separated by spaces: at most one boundary condition and
at most one tag, in either order (`"mirror"`, `"0V mirror"`, `"detector D0"`). A triangle of
`"0V mirror"` goes into both `boundary_elements` and `tagged_faces`. The same result comes from
listing the triangle under two surfaces, `"0V"` and `"mirror"`, since each list is checked on
its own. Any other word is an error.

`Settings::screened` (default `true`; `poisson_import --screening on|off`) is copied into
`MeshProperties::screened`. Turning it off drops the screened term even where a material
has a screening length.

## Rules and checks

- Invalid input throws `std::runtime_error`. Input that is suspicious but usable is
  reported in `info.warnings`.
- Gmsh node ids and physical tags are renumbered to indices starting at 0.
- A tet with a negative volume gets two of its nodes swapped.
- A detector with a voltage (`"detector 10V"`) is a metal, as in Nebula.
- The `.tri` file is not read; it is generated from the mesh.
- A warning says the solution is only fixed up to a constant when nothing prescribes the
  potential: no used Dirichlet surface, no used Robin surface with `alpha > 0`, no volume
  with a voltage, and (when screened) no non-metal volume with a screening length.
- A material given twice, in one file or in two, is an error.
- Every boundary triangle must be an outer face of one tetrahedron; a boundary triangle on an
  interior face shared by two tetrahedra is an error.
- Every tagged face must be a face of one tetrahedron (outer) or two (interior, e.g. a
  zero-thickness mirror or detector inside the mesh), and may be tagged only once. The node
  order of the mesh file is kept; the tag applies from both sides.
- A surface with no triangles is a warning.
- Only triangles belonging to named surfaces in the `.msh` file are added to
  `mesh.boundary_elements` (or `mesh.tagged_faces`). Unlabeled outer faces have no
  `BoundaryElement` entry (nothing is left uninitialized) and are treated as natural
  homogeneous Neumann ($g = 0, \alpha = 0$) by downstream stages.
