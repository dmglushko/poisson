# Verification

Problems with a known exact solution, to check the pipeline against
(`include/verification/`, `src/verification/`, library `poisson_verification`). A case
defines everything about its problem in one C++ class: the geometry (as a gmsh `.geo`
script), the materials, the boundary conditions, the trapped charges and the exact potential
with its gradient. So the mesh a case produces and the formula it is checked against cannot
drift apart. Python only names a case and passes its parameters
(`python/poisson_runner/cases.py`).

Nothing here is part of the solve. Only the `poisson_case` and `poisson_diff` CLIs link this
library, so adding or changing a case does not change the code hash of the import, AMR or
solver stages (and `poisson_case` does not link the error evaluator: unused archive members
are not pulled in).

## Flow

```text
Case(name, params) --poisson_case--> case.geo + case.yaml + case.cha
                   --gmsh--> case.msh --poisson_import--> mesh.h5
mesh_mismatches(mesh, case)          checks that a mesh is the mesh of the case
case.u(x, material), case.grad_u(...)  the exact solution, as plain functions
SolutionField (P1NodalField, ...)    a computed solution, as u_h and grad u_h at a point
ErrorEvaluator(...).evaluate(field, case) --poisson_diff--> errors.h5 + norms in the info
```

**Not here yet** ([issue #6](https://github.com/dmglushko/poisson/issues/6)): sampling a
solution at chosen points, the exact field on a mesh, and comparing solutions on two
different meshes. The `Solution` format is still open; `ErrorEvaluator` only sees a
`SolutionField`, so the P3M solution (FEM field plus an analytical correction near each
charge) plugs in as another adapter rather than a new evaluator. Comparing through a shared
P3M singularity without an exclusion radius will also need a way to evaluate the regular
difference directly (cancelling the singular part) and handle the divergent exact norm when
computing relative errors.

## Interface

```cpp
struct VerificationProblem {
    std::string geometry;                                        // gmsh .geo (OpenCASCADE)
    std::vector<MeshProperties::Material>          materials;    // one per physical volume
    std::vector<MeshProperties::BoundaryCondition> boundary_conditions;
    std::vector<MeshProperties::TrappedCharge>     charges;      // float32-exact positions
    bool   screened = true;
    double default_exclusion_radius = 0;   // nm
    double boundary_error_bound = 0;       // V; 0 when every boundary condition is exact
};

class VerificationCase {
public:
    virtual std::string_view name() const = 0;
    const VerificationProblem& problem() const;
    double                u(const std::array<double, 3>& x, std::size_t material) const;       // NVI
    std::array<double, 3> grad_u(const std::array<double, 3>& x, std::size_t material) const;  // NVI
    std::size_t material_index(std::string_view name) const;
};

std::vector<std::string> mesh_mismatches(const MeshProperties&, const VerificationCase&);
```

- `u` and `grad_u` take the **material** of the point, not just its position: at an
  interface the potential is continuous but its gradient is not, and a faceted mesh of a
  curved interface puts some tets slightly on the other side. The formula of the tet's
  material is used. In the spherical case, points outside the layer's radial interval
  $[r_\text{start}, r_\text{end}]$ use the $C^1$ linear radial extension from the nearest
  endpoint $r_c = \operatorname{clamp}(r, r_\text{start}, r_\text{end})$,
  $u(r_c) + u'(r_c)(r - r_c)$ with gradient $u'(r_c)\,x/\|x\|$, keeping `u` and `grad_u`
  consistent without overflowing strong-screening exponentials.
- Each case has a nested `Settings` validated in its constructor (`std::invalid_argument`,
  including a problem without a unique solution).
- Charge positions are rounded to float32 in the constructor, so the formula, the `.cha`
  file and the imported mesh agree bit for bit.
- `mesh_mismatches` compares an imported mesh with the case: the screened flag, every
  mesh material against the case material of its name (metal, voltage, and for dielectrics
  `eps_r` and `screening_length`; a name can occur twice, e.g. `"gate 5V"` and `"gate 7V"`),
  the set of boundary conditions, the trapped charges, and where things are (each case's
  private `geometry_mismatches`), plus: every boundary triangle is an outer face and every
  outer face has a boundary condition.
  - **Flat cases** (planar layers, the image boxes) know exactly where each face and region
    is, to `1e-9` of the case size: every boundary triangle has the condition the case puts
    there (one off the case's boundary is reported too), every tet lies in its material's
    region. Swapped end conditions, other layer thicknesses and box sizes are caught.
  - **Spheres.** A meshed sphere is a polyhedron inside the sphere: some vertices lie on it,
    others (after AMR, on flat facets) inside. So: every tet vertex within its layer's outer
    radius, and at most half the layer below under its inner radius; some vertex of every
    layer on its outer radius (a too small domain is caught); every boundary triangle carries
    a condition the case puts on a sphere it does not extend past, and some triangle with
    each sphere's condition reaches that sphere (swapped inner/outer conditions are caught).
    No triangle is classified by its own radius, so refined meshes whose new boundary nodes
    lie inside the sphere still match.

## Error evaluation

`include/verification/solution_field.h`, `include/verification/error_evaluator.h`.

### SolutionField

```cpp
struct FieldValue { double u; std::array<double, 3> grad_u; };

class SolutionField {                      // non-owning view of a mesh
public:
    const MeshProperties& mesh() const;
    FieldValue evaluate(uint32_t element, const std::array<double, 4>& barycentric,
                        const std::array<double, 3>& x) const;   // NVI: checks the element
    double vertex_value(uint32_t element, int vertex) const;      // NVI: checks both
private:
    virtual FieldValue value_at(...) const = 0;
    virtual double vertex_value_at(uint32_t element, int vertex) const;   // default: value_at at the vertex
};

class P1NodalField final : public SolutionField {   // a NodalField's u: one value per node
public:
    P1NodalField(const MeshProperties& mesh, const std::vector<double>& u);
};
```

The caller passes the tet, the barycentric coordinates and the point, so an implementation
needs neither a point location nor a coordinate transform; the value is the limit from inside
that tet (gradients jump on faces). `P1NodalField` keeps references to the mesh and `u`
(temporaries are rejected at compile time) and computes one gradient per tet in its
constructor, validating `u` (one finite value per node), the node indices, finite coordinates
and non-zero volumes (`std::invalid_argument`).

### ErrorEvaluator

`Settings { exclusion_radius = -1 (case default), quadrature_degree = 4, check_mesh = true }`,
validated in the constructor (degree in `[0, 20]`, finite radius whose square does not
overflow). `evaluate(field, case)` returns `ErrorEvaluationResult { exclusion_radius,
element_l2_squared, element_h1_squared, element_energy_squared, element_l2_exact_squared,
element_h1_exact_squared, element_energy_exact_squared, element_measured_volume, element_kind,
node_error, info }`.

1. **Mesh check:** before any geometry check runs, `evaluate` validates mesh connectivity
   (tet node and material indices, boundary element node and BC indices, finite node
   coordinates, positive tet volumes), material weights ($\varepsilon_r > 0$, finite
   `screening_length >= 0`), and the resolved exclusion radius (`r0 >= 0` with finite `r0^2`).
   With `check_mesh`, `mesh_mismatches(field.mesh(), case)` (which also checks connectivity)
   must be empty, otherwise `std::invalid_argument` lists the mismatches.
2. **Exclusion around charges** (radius $r_0$, the setting or the case's
   `default_exclusion_radius`), the same rule as AMR's `PointSourceRule::exclude_radius`: with
   $r_0 > 0$, every non-metal tet that intersects the closed ball $|x - p| \le r_0$ around a
   case charge with a non-zero value (`MeshLocator::query_sphere`) is left out as a whole. So
   the measured region is a union of tets: it grows towards the ball as the mesh is refined
   there, and the exact norms (over the same region) change with it; compare relative errors
   across meshes. With $r_0 = 0$ nothing is excluded; quadrature points and nodes where the
   **exact** solution is not finite (exactly on a charge) are skipped and counted, and
   `measured_volume` accumulates only the weights of non-skipped points. With $r_0 > 0$ a
   non-finite exact value can only be a bug in the case, so it throws `std::runtime_error`. A
   non-finite value from the computed `SolutionField` (at a quadrature point or vertex) is
   always rejected (`std::invalid_argument`), and a norm, maximum or node error that overflows
   throws `std::overflow_error`, so an overflow is never written as JSON `null`.
3. **Norms** over the measured region $\Omega_m$ (non-metal, non-excluded tets), $e = u_h - u$,
   per tet with $\varepsilon = \varepsilon_r$ and $c = \varepsilon_r / \lambda^2$ when
   `mesh.screened` and `screening_length > 0` (else 0), from the mesh's own materials:
   $$\|e\|_{L^2}^2 = \int_{\Omega_m} e^2, \qquad |e|_{H^1}^2 = \int_{\Omega_m} |\nabla e|^2, \qquad
   \|e\|_E^2 = \int_{\Omega_m} \left(\varepsilon |\nabla e|^2 + c\, e^2\right),$$
   the energy norm of $-\nabla\cdot(\varepsilon_r \nabla u) + c u = f$, and the same norms of
   $u$ (`l2_exact`, `h1_exact`, `energy_exact`). The tet rule of `quadrature_degree` is used on
   every tet; per-tet error squares, exact squares, measured volumes, and `element_kind`
   (`0` measured, `1` excluded, `2` metal) are outputs (0 for metal and excluded tets), so the
   `.h5` output is self-contained and every scalar in `Info` is a derived summary.
4. **Nodes:** a node is measured if it belongs to a measured or a metal tet. It belongs to the
   first metal tet containing it if there is one, else to the first measured one; its value is
   that tet's `vertex_value`, the exact solution uses that tet's material. `node_error` is
   $u_h - u$ (NaN where not measured: nodes of excluded tets only, which includes every node
   inside an exclusion ball). `max_error` is the largest $|u_h - u|$ over dielectric nodes,
   `metal_potential_error` over metal nodes.

`Info`: `time`, `warnings`, `l2_error`, `h1_error`, `energy_error`, `l2_exact`, `h1_exact`,
`energy_exact`, `max_error`, `metal_potential_error`, `measured_volume`, `excluded_elements`,
`metal_elements`, `skipped_points` (and `poisson_diff` writes `exclusion_radius` next to `Info`
in `--info-out` as well as in the `.h5` header). Warnings: charges and $r_0 = 0$ (the $H^1$ and
energy norms of a point charge diverge, so those numbers and `max_error` depend on where points
fall), skipped points, nothing measured, an exclusion ball that meets no tet, and
`boundary_error_bound = <V>` when the case's boundary conditions only approximate the exact
solution.

There is deliberately no estimator coupling: effectivity ($\eta / \|e\|_E$) is computed in
Python from this info and the AMR info (`poisson_runner.analysis`).

`poisson_diff` (`cli/verification/poisson_diff.cpp`, [cli/architecture.md](../../cli/architecture.md))
wraps a `NodalField` in a `P1NodalField` and writes the per-tet and per-node errors
(`io/error_evaluation_io.h`, its own translation unit) and the info.

## Cases

Lengths in nm. `K = constants::coulomb_constant_nm`, `G(r) = exp(-r/lambda)/r` (`1/r`
without screening). Boundary conditions follow `MeshProperties`:
$\varepsilon_r \partial_n u + \alpha u = g$.

| Name (`name()`) | Class | Problem | Exact? |
|---|---|---|---|
| `planar_layers` | `PlanarLayersCase` | Box `[0, L] x [0, width] x [0, height]`, layers along x (dielectrics with their own `eps_r` and screening length, metals at a voltage or floating), `left` / `right` conditions on `x = 0` / `x = L`, Neumann 0 on the sides | yes |
| `spherical_layers` | `SphericalLayersCase` | Concentric layers from `inner_radius` (a ball if 0, else a shell with an `inner` condition), `outer` condition, optional central `charge` in a dielectric ball | yes |
| `grounded_ball_image` | `GroundedBallImageCase` | Ball, one dielectric, no screening, `u = 0` on the sphere, a charge anywhere inside (Kelvin image `-qR/d` at `p R^2/d^2`) | yes |
| `half_space_image` | `HalfSpaceImageCase` | Box `[-W, W]^2 x [0, H]`, charge at `(0, 0, d)`, plane `z = 0` Dirichlet 0 (image `-q`) or Neumann 0 (image `+q`), other faces `u = 0` | far faces approximate |
| `dielectric_interface` | `DielectricInterfaceCase` | Box `[-W, W]^2 x [-H, H]`, `upper` (z > 0) and `lower` media with the same screening length, charge at `(0, 0, d)` in `upper`, all faces `u = 0` | far faces approximate |

The layered cases cover the slab and shell cases of the verification plan: a straight line
between two voltages, Neumann or Robin ends, two dielectrics, floating and prescribed metals,
screened slabs (`cosh`/`sinh` profiles), a Robin end that acts as an infinitely long slab,
two screened layers, shells, and a central charge with Dirichlet, Neumann or Robin outer
conditions and dielectric shells around it.

### How the layered cases are solved

In a dielectric layer with `k = 1/lambda` (0 without screening, or when `screened` is false),
the potential is a combination of two basis functions:

| | planar (`s = x`) | spherical (`s = r`) | ball (`r` from 0) |
|---|---|---|---|
| `k = 0` | `1`, `s - mid` | the same divided by `r` (`1/r`, `1 - mid/r`) | `1` |
| `0 < k L < 1` | `cosh(k(s - mid))`, `sinh(k(s - mid))/k` | the same divided by `r` | `sinh(k r)/r` (scaled) |
| `k L >= 1` | `exp(-k(s - start))`, `exp(-k(end - s))` | the same divided by `r` | `sinh(k r)/r` (scaled) |

The decaying exponentials keep every basis function at most 1 in its layer, so thick and
strongly screened layers do not overflow. A ball with a central charge adds
`q K / eps_r * G(r)`. A metal layer is one potential: given, or one unknown when floating.

The coefficients follow from one small dense system (Eigen full-pivot LU, rows equilibrated):

- between two dielectrics: `u` and the flux `eps_r du/ds` (times `r^2` for spheres) are continuous;
- next to a metal: `u` equals the metal potential;
- a floating metal carries no net charge: the flux into it equals the flux out of it;
- the two end conditions (Dirichlet, Neumann or Robin, with the outward normal).

Uniqueness is decided structurally: two solutions differ by a field of zero energy, so by a
constant, which a Dirichlet end, a Robin end with `alpha > 0`, a metal at a voltage or a
screened dielectric forces to 0. Without any of them (for example Neumann everywhere and no
screening) the case is rejected as having no unique solution. When screening alone fixes it,
the constant is set by terms of order `(L / lambda)^2` (L the whole problem's size); below
`1e-10` they are lost to rounding, so such a case is rejected as too ill-conditioned rather
than solved wrongly. Otherwise the system is solved, and a large residual or an estimated
reciprocal condition number below `1e-12` is reported as too ill-conditioned. A layer with `k L < 1` uses the
centred pair `cosh(k t)`, `sinh(k t) / k` (`t` from the layer middle; `1`, `t` at `k = 0`)
instead of the two exponentials, which become indistinguishable as `k -> 0`; this keeps
very weak screening (screening length far above the size) accurate. A metal layer at an end needs Neumann 0 on that end face, and two
adjacent metals must be merged into one layer.

### Parameters (JSON)

`poisson_case` reads a case as
`{"name": <name>, "params": {...}}` (`cli/verification/case_config.h`, the only place the
parameter names appear). Unknown names, unknown or missing parameters and wrong types are
errors. A boundary condition is `{"type": "dirichlet" | "neumann" | "robin", "value": v,
"alpha": a}` (`alpha` only for Robin); a layer is `{"name", "thickness", "eps_r" = 1,
"screening_length" = 0, "metal" = false, "voltage"}` (`voltage` only for a metal; without it
the metal floats).

| Case | Parameters (defaults) |
|---|---|
| `planar_layers` | `layers` (required), `left` (Dirichlet 0), `right` (Dirichlet 1), `width` (1), `height` (1), `screened` (true) |
| `spherical_layers` | `layers` (required), `inner_radius` (0), `inner` (required iff `inner_radius > 0`), `outer` (Dirichlet 0), `charge` (0), `screened` (true) |
| `grounded_ball_image` | `radius` (10), `eps_r` (1), `charge` (-1), `position` ([3, 0, 0]) |
| `half_space_image` | `eps_r` (1), `screening_length` (1), `charge` (-1), `distance` (2), `half_width` (20), `height` (20), `plane` ("dirichlet" or "neumann"), `screened` (true) |
| `dielectric_interface` | `eps_upper` (1), `eps_lower` (4), `screening_length` (1), `charge` (-1), `distance` (2), `half_width` (20), `half_height` (20), `screened` (true) |

Material names are a letter followed by letters, digits or `_`; `vacuum` and names starting
with `detector` are rejected, since the importer gives them a special meaning. The image cases name their materials
`medium`, or `upper` and `lower`.

### Approximate far faces

The half-space and interface formulas hold in an infinite domain; on the box, the far faces
are set to `u = 0`, which the formula is not. `problem().boundary_error_bound` bounds
`|u_exact|` there (from the nearest far face, e.g. `|q| K / eps_r * G(min(W, H - d))` for a
Dirichlet plane). With screening and a box many screening lengths wide it is negligible
(`e^-20`); without screening it is not, and errors below it mean nothing. The bound and a
warning are in the `poisson_case` info.

## Generated input files

`make_case_inputs(case)` returns a `CaseInputsResult { geometry, materials, charges, info }`:

- **`.geo`**: OpenCASCADE boxes or spheres, fragmented so that every interface is a mesh
  face. Volumes and faces are picked by bounding boxes (thin boxes around each face of a box;
  nested boxes for concentric spheres), grown by a quarter of the smallest size of the case
  (well above OpenCASCADE's tolerance, well below the distance to any other face) and named for the importer: a volume after its
  material, with `" <V>V"` for a prescribed metal; a surface after its condition (`"0V"`,
  `"D0"`, `"R0.5,0.1"`), with one physical group per distinct name. Mesh sizes are the `.geo`
  constants `h_max`, `h_min` and (cases with charges) `h_charge`, `r_fine`, `r_coarse`:
  `h_charge > 0` adds a Distance + Threshold field around the charges. The caller sets them
  with `gmsh -setnumber`.
- **`.yaml`**: one `---` document per material (`epsilon_r`, `screening_length` in nm, or
  `band_structure: model: metal`). Numbers are written in their shortest exact form, so the
  importer reads back exactly the same doubles.
- **`.cha`**: the charges (float32 position, int32 value); empty without charges.

## Tests

`tests/test_verification.cpp`:

- the ErrorEvaluator on structured box meshes of the cases (no gmsh needed): an exact
  interpolant with a floating metal has zero error, a constant offset is exactly that error
  (and no energy without screening); on a screened slab the energy squares are
  $\varepsilon\,h1 + c\,l2$ tet by tet, the interpolation error converges at order 2 (L2) and
  1 (H1, energy), the exact field as a `SolutionField` has zero error; a mesh with screening
  off or of another case is rejected unless `check_mesh` is off; on a half-space box with the
  charge on a node, exactly the `query_sphere` tets are excluded, `node_error` is NaN exactly on
  nodes of excluded tets only, larger radii measure subsets, $r_0 = 0$ warns, non-finite field
  values are skipped; two media are weighted with their own $\varepsilon$ and $c$; settings,
  `P1NodalField` and mesh validation;

- every layered and image case matches its closed form from the verification plan
  (straight lines, two dielectrics, floating and prescribed metals, screened slabs, the Robin
  "infinite slab", two screened layers with the closed-form interface potential, shells,
  Coulomb and Yukawa balls with Dirichlet, Neumann and Robin ends, a dielectric ball in a
  shell, a floating metal cage);
- finite-difference checks that each formula satisfies $-\varepsilon_r \Delta u + c u = 0$,
  that `grad_u` is its gradient, and the interface and boundary conditions;
- invalid settings and problems without a unique solution are rejected;
- the generated `.yaml`, `.geo` names and `.cha` bytes;
- with gmsh installed: each case is meshed and imported and matches its case
  (`mesh_mismatches` is empty), including thin layers, charges with a refined mesh around
  them, and a thin shell refined twice with AMR; meshes of another case are caught (other
  `eps_r`, swapped end or shell conditions, other layer thickness or box size, a too small
  ball, a missing boundary triangle, a second volume of a material with another voltage,
  screening off at import), and the evaluator on an imported charged ball (default exclusion,
  relative energy error falling under refinement).

`tests/test_verification_runner.py` runs the chain through the Python stages (meshes of
several cases and sizes, caching, saved runs keeping their case, the gmsh `.geo` guard, the
CLI not publishing part of its outputs, `diff_solution` and `mesh_stats` against closed-form
norms, `amr_loop` and evaluating its saved run).
