// Tests for the verification cases: the exact solutions satisfy the equation, the boundary
// and interface conditions, and match closed forms; invalid settings are rejected; the
// generated input files import into a mesh that matches the case (with gmsh, if installed),
// and meshes of other problems are caught. Also the ErrorEvaluator: its norms, the exclusion
// around charges, the node rule, the SolutionField abstraction and its validation.

#include "amr/red_green_refinement.h"
#include "common/constants.h"
#include "common/mesh_locator.h"
#include "common/quadrature.h"
#include "importer/importer.h"
#include "test_support.h"
#include "verification/case_inputs.h"
#include "verification/error_evaluator.h"
#include "verification/image_cases.h"
#include "verification/layered_cases.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

double verification_distance(const std::array<double, 3>& a, const std::array<double, 3>& b) {
    return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}
using Vec3 = std::array<double, 3>;
using BcType = MeshProperties::BcType;
using BC = MeshProperties::BoundaryCondition;

void check_near(int line, double actual, double expected, double tolerance) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::cerr << "FAILED line " << line << ": " << actual << " != " << expected << " (tolerance " << tolerance << ")\n";
        ++failures;
    }
}

#define CHECK_INVALID(call, expected) check_throws<std::invalid_argument>(__LINE__, [&] { call; }, expected)

constexpr double K = poisson::constants::coulomb_constant_nm;
const BC dirichlet0{BcType::Dirichlet, 0, std::nullopt};

BC dirichlet(double u) { return {BcType::Dirichlet, u, std::nullopt}; }
BC neumann(double g) { return {BcType::Neumann, g, std::nullopt}; }
BC robin(double alpha, double g) { return {BcType::Robin, g, alpha}; }

VerificationLayer dielectric(const std::string& name, double thickness, double eps, double lambda = 0) {
    return {name, thickness, eps, lambda, false, std::nullopt};
}
VerificationLayer metal(const std::string& name, double thickness, std::optional<double> voltage = std::nullopt) {
    return {name, thickness, 1, 0, true, voltage};
}

// c = eps_r / lambda^2 where screened, else 0.
double reaction(const VerificationCase& c, std::size_t m) {
    const auto& material = c.problem().materials[m];
    return c.problem().screened && material.screening_length > 0
               ? material.eps_r / (material.screening_length * material.screening_length)
               : 0;
}

// The exact solution satisfies -eps lap u + c u = 0 at x (finite differences, relative to the
// size of the terms) and grad_u matches the finite-difference gradient.
void check_pde(int line, const VerificationCase& c, const Vec3& x, std::size_t m, double tolerance = 1e-5) {
    const double h = 1e-4;
    const double u0 = c.u(x, m);
    double lap = 0, scale = std::abs(reaction(c, m) * u0);
    const Vec3 g = c.grad_u(x, m);
    for (int k = 0; k < 3; ++k) {
        Vec3 a = x, b = x;
        a[k] += h;
        b[k] -= h;
        const double ua = c.u(a, m), ub = c.u(b, m);
        lap += (ua - 2 * u0 + ub) / (h * h);
        const double fd = (ua - ub) / (2 * h);
        scale = std::max(scale, std::abs(fd) / 1.0);
        check_near(line, g[k], fd, 1e-6 * (1 + std::abs(fd)));
    }
    const double eps = c.problem().materials[m].eps_r;
    const double residual = -eps * lap + reaction(c, m) * u0;
    if (!(std::abs(residual) <= tolerance * (1 + eps * scale + std::abs(reaction(c, m) * u0)))) {
        std::cerr << "FAILED line " << line << ": PDE residual " << residual << " at (" << x[0] << ", " << x[1] << ", "
                  << x[2] << ") in material " << m << "\n";
        ++failures;
    }
}
#define CHECK_PDE(...) check_pde(__LINE__, __VA_ARGS__)

// grad_u is the gradient of u at x (central differences with step h, relative tolerance).
void check_gradient(int line, const VerificationCase& c, const Vec3& x, std::size_t m, double h = 1e-5) {
    const Vec3 g = c.grad_u(x, m);
    double scale = 0;
    for (const double v : g) scale = std::max(scale, std::abs(v));
    for (int k = 0; k < 3; ++k) {
        Vec3 a = x, b = x;
        a[k] += h;
        b[k] -= h;
        const double ua = c.u(a, m), ub = c.u(b, m);
        if (!std::isfinite(ua) || !std::isfinite(ub) || !std::isfinite(g[k])) {
            std::cerr << "FAILED line " << line << ": u or grad_u is not finite near (" << x[0] << ", " << x[1] << ", " << x[2] << ")\n";
            ++failures;
            return;
        }
        check_near(line, g[k], (ua - ub) / (2 * h), 1e-6 * (1 + scale));
    }
}
#define CHECK_GRADIENT(...) check_gradient(__LINE__, __VA_ARGS__)

// ---------------------------------------------------------------- planar layers

void test_planar() {
    // A1: one dielectric between two Dirichlet faces: a straight line.
    {
        PlanarLayersCase c({{dielectric("oxide", 2, 3.9)}, dirichlet(0.5), dirichlet(1.5), 1, 1, true});
        CHECK_NEAR(c.u({0.5, 0.3, 0.3}, 0), 0.75, 1e-14);
        CHECK_NEAR(c.grad_u({0.5, 0.3, 0.3}, 0)[0], 0.5, 1e-14);
        CHECK(c.problem().boundary_conditions.size() == 3);   // 0.5V, 1.5V, D0
        CHECK(c.problem().charges.empty() && c.problem().default_exclusion_radius == 0);
    }
    // A2: Dirichlet V0 at x = 0, Neumann g at x = L: u = V0 + g / eps x.
    {
        PlanarLayersCase c({{dielectric("oxide", 2, 4)}, dirichlet(1), neumann(0.2), 1, 1, true});
        CHECK_NEAR(c.u({1.5, 0, 0}, 0), 1 + 0.2 / 4 * 1.5, 1e-14);
    }
    // A3: Robin at x = L: b = (g - alpha V0) / (eps + alpha L).
    {
        const double eps = 3.9, alpha = 0.6, g = 0.25, V0 = 0.4, L = 2;
        PlanarLayersCase c({{dielectric("oxide", L, eps)}, dirichlet(V0), robin(alpha, g), 1, 1, true});
        const double b = (g - alpha * V0) / (eps + alpha * L);
        CHECK_NEAR(c.u({1.2, 0, 0}, 0), V0 + b * 1.2, 1e-14);
    }
    // A4: a metal at a prescribed voltage at the start, its end face insulated.
    {
        PlanarLayersCase c({{metal("gate", 1, 0.7), dielectric("oxide", 2, 3.9)}, neumann(0), dirichlet(0.1), 1, 1, true});
        CHECK_NEAR(c.u({0.5, 0, 0}, 0), 0.7, 1e-15);
        CHECK_NEAR(c.u({2, 0, 0}, 1), 0.7 + (0.1 - 0.7) * 0.5, 1e-14);
        CHECK(c.problem().materials[0].is_metal && c.problem().materials[0].voltage == 0.7);
    }
    // B: two dielectrics: the same flux D through both.
    {
        const double e1 = 3.9, e2 = 11.7, a = 1, L = 3, V0 = 0, V1 = 1;
        PlanarLayersCase c({{dielectric("a", a, e1), dielectric("b", L - a, e2)}, dirichlet(V0), dirichlet(V1), 1, 1, true});
        const double D = (V1 - V0) / (a / e1 + (L - a) / e2);
        CHECK_NEAR(c.u({0.5, 0, 0}, 0), V0 + D * 0.5 / e1, 1e-14);
        CHECK_NEAR(c.u({2, 0, 0}, 1), V0 + D * a / e1 + D * 1 / e2, 1e-14);
        CHECK_NEAR(c.u({a, 0, 0}, 0), c.u({a, 0, 0}, 1), 1e-14);
    }
    // C1 / C2: a floating metal passes the flux on; a metal at a voltage splits the problem.
    {
        const double e1 = 2, e2 = 5, a = 1, b = 2, L = 4, V0 = 0, V1 = 1;
        PlanarLayersCase floating(
            {{dielectric("left", a, e1), metal("plate", b - a), dielectric("right", L - b, e2)}, dirichlet(V0), dirichlet(V1), 1, 1, true});
        const double D = (V1 - V0) / (a / e1 + (L - b) / e2);
        const double Vm = V0 + D * a / e1;
        CHECK_NEAR(floating.u({1.5, 0, 0}, 1), Vm, 1e-14);
        CHECK_NEAR(floating.u({3, 0, 0}, 2), Vm + D / e2, 1e-14);
        PlanarLayersCase fixed(
            {{dielectric("left", a, e1), metal("plate", b - a, 0.25), dielectric("right", L - b, e2)}, dirichlet(V0), dirichlet(V1), 1, 1, true});
        CHECK_NEAR(fixed.u({0.5, 0, 0}, 0), 0.125, 1e-14);
        CHECK_NEAR(fixed.u({3, 0, 0}, 2), 0.25 + 0.75 * 0.5, 1e-14);
    }
    // D1: screened slab between two voltages.
    {
        const double lam = 0.8, L = 3, V0 = 0.3, V1 = 1.7;
        PlanarLayersCase c({{dielectric("doped", L, 11.7, lam)}, dirichlet(V0), dirichlet(V1), 1, 1, true});
        const double x = 1.1;
        CHECK_NEAR(c.u({x, 0, 0}, 0), (V0 * std::sinh((L - x) / lam) + V1 * std::sinh(x / lam)) / std::sinh(L / lam), 1e-13);
        CHECK_PDE(c, {x, 0.5, 0.5}, 0);
        // Screening off: the same material gives a straight line.
        PlanarLayersCase off({{dielectric("doped", L, 11.7, lam)}, dirichlet(V0), dirichlet(V1), 1, 1, false});
        CHECK_NEAR(off.u({x, 0, 0}, 0), V0 + (V1 - V0) * x / L, 1e-14);
    }
    // D2: Robin alpha = eps / lambda acts as an infinitely long slab: u = V0 exp(-x / lambda).
    {
        const double eps = 3.9, lam = 1.2, V0 = 0.8;
        PlanarLayersCase c({{dielectric("doped", 3, eps, lam)}, dirichlet(V0), robin(eps / lam, 0), 1, 1, true});
        CHECK_NEAR(c.u({2.2, 0, 0}, 0), V0 * std::exp(-2.2 / lam), 1e-13);
    }
    // D3: two screened layers; the interface potential has a closed form.
    {
        const double e1 = 3.9, l1 = 1.3, e2 = 11.7, l2 = 0.7, a = 2, L = 5, V0 = 0.3, V1 = 1.7;
        PlanarLayersCase c({{dielectric("a", a, e1, l1), dielectric("b", L - a, e2, l2)}, dirichlet(V0), dirichlet(V1), 1, 1, true});
        const double s1 = std::sinh(a / l1), c1 = std::cosh(a / l1), s2 = std::sinh((L - a) / l2), c2 = std::cosh((L - a) / l2);
        const double Vm = (e1 / l1 * V0 / s1 + e2 / l2 * V1 / s2) / (e1 / l1 * c1 / s1 + e2 / l2 * c2 / s2);
        CHECK_NEAR(c.u({a, 0, 0}, 0), Vm, 1e-13);
        CHECK_NEAR(c.u({a, 0, 0}, 1), Vm, 1e-13);
        CHECK_NEAR(e1 * c.grad_u({a, 0, 0}, 0)[0], e2 * c.grad_u({a, 0, 0}, 1)[0], 1e-12);
        CHECK_PDE(c, {1, 0.5, 0.5}, 0);
        CHECK_PDE(c, {4, 0.5, 0.5}, 1);
    }
    // A thick, strongly screened layer stays finite (no overflow in the basis).
    {
        PlanarLayersCase c({{dielectric("doped", 400, 1, 0.5)}, dirichlet(1), dirichlet(2), 1, 1, true});
        CHECK_NEAR(c.u({0, 0, 0}, 0), 1, 1e-12);
        CHECK_NEAR(c.u({400, 0, 0}, 0), 2, 1e-12);
        CHECK_NEAR(c.u({200, 0, 0}, 0), 0, 1e-12);
    }

    // Invalid settings.
    CHECK_INVALID(PlanarLayersCase({{}, dirichlet0, dirichlet0, 1, 1, true}), "at least one layer");
    CHECK_INVALID(PlanarLayersCase({{dielectric("1x", 1, 1)}, dirichlet0, dirichlet0, 1, 1, true}), "must start with a letter");
    CHECK_INVALID(PlanarLayersCase({{dielectric("vacuum", 1, 1)}, dirichlet0, dirichlet0, 1, 1, true}), "special meaning");
    CHECK_INVALID(PlanarLayersCase({{dielectric("a", 1, 1), dielectric("a", 1, 1)}, dirichlet0, dirichlet0, 1, 1, true}),
                  "two layers are named 'a'");
    CHECK_INVALID(PlanarLayersCase({{dielectric("a", 0, 1)}, dirichlet0, dirichlet0, 1, 1, true}), "thickness must be positive");
    CHECK_INVALID(PlanarLayersCase({{dielectric("a", 1, 1), metal("m", 1), metal("n", 1, 1.0), dielectric("b", 1, 1)},
                                    dirichlet0, dirichlet0, 1, 1, true}),
                  "both metals");
    CHECK_INVALID(PlanarLayersCase({{metal("m", 1, 1.0), dielectric("b", 1, 1)}, dirichlet0, dirichlet0, 1, 1, true}),
                  "must then be Neumann 0");
    CHECK_INVALID(PlanarLayersCase({{dielectric("a", 1, 1)}, neumann(0), neumann(1), 1, 1, true}), "no unique solution");
    CHECK_INVALID(PlanarLayersCase({{dielectric("a", 1, 1)}, dirichlet0, BC{BcType::Robin, 0, -1.0}, 1, 1, true}),
                  "alpha must not be negative");
    CHECK_INVALID(PlanarLayersCase({{dielectric("a", 1, 1)}, dirichlet0, BC{BcType::Robin, 0, std::nullopt}, 1, 1, true}),
                  "needs alpha");
    VerificationLayer bad = dielectric("a", 1, 1);
    bad.voltage = 1;
    CHECK_INVALID(PlanarLayersCase({{bad}, dirichlet0, dirichlet0, 1, 1, true}), "is not a metal");
    // All-Neumann is fine with screening.
    PlanarLayersCase screened({{dielectric("a", 1, 1, 0.5)}, neumann(0.1), neumann(0), 1, 1, true});
    CHECK_PDE(screened, {0.5, 0.5, 0.5}, 0);
}

// ---------------------------------------------------------------- spherical layers

void test_spherical() {
    // E1 / E2: a shell between two voltages.
    {
        const double R1 = 1, R2 = 4, V1 = 0.5, V2 = -0.2;
        SphericalLayersCase c({{dielectric("shell", R2 - R1, 3.9)}, R1, dirichlet(V1), dirichlet(V2), 0, true});
        const double B = (V1 - V2) / (1 / R1 - 1 / R2), A = V1 - B / R1;
        CHECK_NEAR(c.u({0, 2.2, 0}, 0), A + B / 2.2, 1e-13);
        const double lam = 0.8;
        SphericalLayersCase s({{dielectric("shell", R2 - R1, 3.9, lam)}, R1, dirichlet(V1), dirichlet(V2), 0, true});
        const double r = 2.2;
        const double expected =
            (V1 * R1 * std::sinh((R2 - r) / lam) + V2 * R2 * std::sinh((r - R1) / lam)) / (r * std::sinh((R2 - R1) / lam));
        CHECK_NEAR(s.u({r / std::sqrt(3.0), r / std::sqrt(3.0), r / std::sqrt(3.0)}, 0), expected, 1e-13);
        CHECK_PDE(s, {1.2, -1.1, 1.0}, 0);
        CHECK(s.problem().charges.empty());
        CHECK_INVALID(SphericalLayersCase({{dielectric("shell", 1, 1)}, 1, std::nullopt, dirichlet0, 0, true}),
                      "needs an inner boundary condition");
        CHECK_INVALID(SphericalLayersCase({{dielectric("shell", 1, 1)}, 1, dirichlet0, dirichlet0, -1, true}),
                      "central charge needs a dielectric ball");
    }
    // F1-F3: the charge at the centre of a ball, with each kind of outer condition.
    {
        const double eps = 3.9, lam = 2, R = 10;
        const int q = -1;
        const auto yukawa = [&](double r) { return q * K / eps * std::exp(-r / lam) / r; };
        const double g = -q * K * std::exp(-R / lam) * (1 / (R * R) + 1 / (lam * R));
        SphericalLayersCase f1({{dielectric("ball", R, eps, lam)}, 0, std::nullopt, dirichlet(yukawa(R)), q, true});
        SphericalLayersCase f2({{dielectric("ball", R, eps, lam)}, 0, std::nullopt, neumann(g), q, true});
        SphericalLayersCase f3({{dielectric("ball", R, eps, lam)}, 0, std::nullopt, robin(eps * (1 / R + 1 / lam), 0), q, true});
        for (const SphericalLayersCase* c : {&f1, &f2, &f3}) {
            CHECK_NEAR(c->u({3, 0, 4}, 0), yukawa(5), 1e-12);
            CHECK_NEAR(c->u({0.01, 0, 0}, 0), yukawa(0.01), 1e-9);
            CHECK_PDE(*c, {2, 3, 1}, 0);
            CHECK(c->problem().charges.size() == 1 && c->problem().charges[0].value == q);
            CHECK(c->problem().default_exclusion_radius == 1);
        }
        // Unscreened Neumann has no unique solution; unscreened Robin does.
        CHECK_INVALID(SphericalLayersCase({{dielectric("ball", R, eps)}, 0, std::nullopt, neumann(g), q, true}), "no unique solution");
        SphericalLayersCase coulomb({{dielectric("ball", R, eps)}, 0, std::nullopt, robin(eps / R, 0), q, true});
        CHECK_NEAR(coulomb.u({0, 0, 5}, 0), q * K / (eps * 5), 1e-12);
    }
    // F4: a dielectric ball inside a shell, grounded outside, unscreened.
    {
        const double e1 = 2, e2 = 5, a = 1.5, R = 4;
        const int q = 1;
        SphericalLayersCase c({{dielectric("core", a, e1), dielectric("shell", R - a, e2)}, 0, std::nullopt, dirichlet0, q, true});
        CHECK_NEAR(c.u({1, 0, 0}, 0), q * K / (e1 * 1) + q * K * (1 / (e2 * a) - 1 / (e2 * R) - 1 / (e1 * a)), 1e-12);
        CHECK_NEAR(c.u({0, 3, 0}, 1), q * K / e2 * (1.0 / 3 - 1 / R), 1e-12);
    }
    // A floating metal shell keeps no net charge: outside it, the field is that of the bare charge.
    {
        const double eps = 2, R = 6;
        const int q = 1;
        SphericalLayersCase c(
            {{dielectric("core", 2, eps), metal("cage", 1), dielectric("outside", R - 3, eps)}, 0, std::nullopt, dirichlet0, q, true});
        CHECK_NEAR(c.u({0, 0, 4}, 2), q * K / eps * (1.0 / 4 - 1 / R), 1e-12);
        CHECK_NEAR(c.u({0, 2.5, 0}, 1), q * K / eps * (1.0 / 3 - 1 / R), 1e-12);
        CHECK(c.grad_u({0, 2.5, 0}, 1) == (Vec3{0, 0, 0}));
    }
    // Screened core and shell with different screening lengths and a charge: the conditions hold.
    {
        SphericalLayersCase c({{dielectric("core", 2, 3, 0.7), dielectric("shell", 3, 9, 1.4)}, 0, std::nullopt, robin(0.3, 0.01), -2, true});
        const double r = 2, h = 1e-6;
        CHECK_NEAR(c.u({0, 0, r}, 0), c.u({0, 0, r}, 1), 1e-12);
        CHECK_NEAR(3 * c.grad_u({0, 0, r}, 0)[2], 9 * c.grad_u({0, 0, r}, 1)[2], 1e-10);
        // One-sided inside the shell: beyond r = 5 the formula is extended linearly in r.
        const double du = (c.u({0, 0, 5}, 1) - c.u({0, 0, 5 - 2 * h}, 1)) / (2 * h);
        CHECK_NEAR(9 * du + 0.3 * c.u({0, 0, 5}, 1), 0.01, 1e-7);
        CHECK_NEAR(9 * c.grad_u({0, 0, 5}, 1)[2] + 0.3 * c.u({0, 0, 5}, 1), 0.01, 1e-12);
        CHECK_NEAR(c.u({0, 0, 5.5}, 1), c.u({0, 0, 5}, 1) + 0.5 * c.grad_u({0, 0, 5}, 1)[2], 1e-14);
        CHECK_PDE(c, {0.5, 0.6, 0.7}, 0);
        CHECK_PDE(c, {2.5, 2.0, 1.0}, 1);
    }
}

// Points of a layer slightly outside it (the faceted mesh of a sphere): u is extended in r so
// that grad_u stays its exact gradient, C^1 across the sphere, without overflow.
void test_layer_extension() {
    // A screened shell between two spheres. On the cavity side of the inner sphere (a shell tet
    // on a flat facet of it) and just past the outer sphere, grad_u is the gradient of u.
    SphericalLayersCase shell({{dielectric("shell", 3, 3.9, 0.8)}, 1, dirichlet(0.5), dirichlet(-0.2), 0, true});
    const Vec3 dir{0.48, -0.6, 0.64};   // unit length
    const auto at = [&](double r) { return Vec3{r * dir[0], r * dir[1], r * dir[2]}; };
    for (const double r : {0.9, 0.97, 0.999, 4.001, 4.03, 4.1}) CHECK_GRADIENT(shell, at(r), 0);
    // C^1 across the spheres: u and grad u agree from both sides to first order.
    for (const double r : {1.0, 4.0}) {
        const double d = 1e-7;
        const Vec3 gi = shell.grad_u(at(r - d), 0), go = shell.grad_u(at(r + d), 0);
        for (int k = 0; k < 3; ++k) CHECK_NEAR(gi[k], go[k], 1e-5 * (1 + std::abs(go[k])));
        CHECK_NEAR(shell.u(at(r - d), 0), shell.u(at(r + d), 0), 1e-6);
    }
    // The extension is linear in r: the value at r_c plus u'(r_c) (r - r_c).
    const double u1 = shell.u(at(1), 0), g1 = shell.grad_u(at(1), 0)[0] / dir[0];
    CHECK_NEAR(shell.u(at(0.9), 0), u1 + g1 * (0.9 - 1), 1e-13);

    // Strong screening (lambda = 1e-3 nm): the analytical continuation 0.5 nm into the cavity
    // grows like exp(500); the extension stays finite and consistent.
    SphericalLayersCase strong({{dielectric("shell", 2, 11.7, 1e-3)}, 1, dirichlet(1), dirichlet(0), 0, true});
    for (const double r : {0.5, 0.95, 3.2}) {
        CHECK(std::isfinite(strong.u(at(r), 0)));
        CHECK_GRADIENT(strong, at(r), 0, 1e-6);
    }

    // A charged two-layer ball: the core just past its outer radius, the shell on the core's side.
    SphericalLayersCase ball({{dielectric("core", 2, 3, 0.7), dielectric("shell", 3, 9, 1.4)}, 0, std::nullopt, robin(0.3, 0.01), -2, true});
    for (const double r : {2.02, 2.1}) CHECK_GRADIENT(ball, at(r), 0);
    for (const double r : {1.9, 1.98, 5.05}) CHECK_GRADIENT(ball, at(r), 1);

    // Planar layers use the layer's formula itself outside the layer (u and grad_u at the
    // same x), so they are consistent there too.
    PlanarLayersCase planar({{dielectric("a", 1, 2, 0.3), dielectric("b", 1, 5)}, dirichlet(0), dirichlet(1), 1, 1, true});
    for (const double x : {-1e-3, 0.5, 1.001}) CHECK_GRADIENT(planar, Vec3{x, 0.5, 0.5}, 0);
    for (const double x : {0.999, 2.001}) CHECK_GRADIENT(planar, Vec3{x, 0.5, 0.5}, 1);
}

// ---------------------------------------------------------------- image cases

void test_images() {
    {
        GroundedBallImageCase c({5, 3.9, -1, {0.3, -1.1, 1.6}});
        std::mt19937 rng(7);
        std::normal_distribution<double> n;
        for (int i = 0; i < 10; ++i) {
            Vec3 x{n(rng), n(rng), n(rng)};
            const double r = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
            for (auto& v : x) v *= 5 / r;
            CHECK_NEAR(c.u(x, 0), 0, 1e-14);
        }
        CHECK_PDE(c, {-2, 1, -1}, 0);
        // The charge as stored in .cha (float32).
        CHECK(c.problem().charges[0].position[0] == static_cast<double>(0.3f));
        GroundedBallImageCase centred({5, 2, 1, {0, 0, 0}});
        CHECK_NEAR(centred.u({0, 0, 2}, 0), K / 2 * (0.5 - 0.2), 1e-14);
        CHECK_INVALID(GroundedBallImageCase({5, 2, 1, {5, 0, 0}}), "inside the ball");
    }
    {
        HalfSpaceImageCase dir({3.9, 1.5, -1, 2, 20, 20, HalfSpaceImageCase::Plane::Dirichlet, true});
        CHECK_NEAR(dir.u({0.7, -0.3, 0}, 0), 0, 1e-15);
        CHECK_PDE(dir, {0.4, 0.5, 1}, 0);
        HalfSpaceImageCase neu({3.9, 1.5, -1, 2, 20, 20, HalfSpaceImageCase::Plane::Neumann, true});
        CHECK_NEAR(neu.grad_u({0.7, -0.3, 0}, 0)[2], 0, 1e-14);
        CHECK(dir.problem().boundary_error_bound > 0 && dir.problem().boundary_error_bound < 1e-6);
        CHECK(neu.problem().boundary_conditions.size() == 2);
    }
    {
        DielectricInterfaceCase c({3.9, 11.7, 1.5, -1, 1, 20, 20, true});
        const Vec3 x{0.7, 0.4, 0};
        CHECK_NEAR(c.u(x, 0), c.u(x, 1), 1e-14);
        CHECK_NEAR(3.9 * c.grad_u(x, 0)[2], 11.7 * c.grad_u(x, 1)[2], 1e-12);
        CHECK_PDE(c, {0.3, 0.2, 0.5}, 0);
        CHECK_PDE(c, {0.3, 0.2, -0.5}, 1);
        CHECK(c.problem().materials[0].name == "upper" && c.problem().materials[1].name == "lower");
        CHECK(c.material_index("lower") == 1);
        CHECK_INVALID(c.material_index("middle"), "no material named 'middle'");
        CHECK_INVALID(c.u(x, 2), "out of range");
    }
}

// ---------------------------------------------------------------- review regressions

void test_regressions() {
    // A single metal layer at a voltage is that voltage everywhere.
    PlanarLayersCase metal_only({{metal("gate", 1, 5.0)}, neumann(0), neumann(0), 1, 1, true});
    CHECK(metal_only.u({0.5, 0.5, 0.5}, 0) == 5.0);
    SphericalLayersCase metal_ball({{metal("core", 1, 2.0)}, 0, std::nullopt, neumann(0), 0, true});
    CHECK(metal_ball.u({0, 0, 0.5}, 0) == 2.0);

    // Weak screening is unique and solved accurately (no false "no unique solution").
    {
        const double eps = 3.9, lam = 1e4;
        SphericalLayersCase shell({{dielectric("shell", 1, eps, lam)}, 1, neumann(0), neumann(1), 0, true});
        // u carries a large constant (about (r / lambda)^-2), so the difference step is not tiny.
        const double h = 1e-3, du = (shell.u({0, 0, 1.5 + h}, 0) - shell.u({0, 0, 1.5 - h}, 0)) / (2 * h);
        CHECK_NEAR(eps * shell.grad_u({0, 0, 2}, 0)[2], 1, 1e-6);
        CHECK_NEAR(shell.grad_u({0, 0, 1}, 0)[2], 0, 1e-6);
        CHECK_NEAR(du, shell.grad_u({0, 0, 1.5}, 0)[2], 1e-5);
        PlanarLayersCase almost_linear({{dielectric("doped", 1, 1, 1e11)}, dirichlet(0), dirichlet(1), 1, 1, true});
        CHECK_NEAR(almost_linear.u({0.25, 0, 0}, 0), 0.25, 1e-12);
        // Screening this weak as the only thing fixing the potential is rejected, not solved wrongly.
        CHECK_INVALID(PlanarLayersCase({{dielectric("a", 1, 1, 1e8), dielectric("b", 1, 1)}, neumann(-1), neumann(1), 1, 1, true}),
                      "too ill-conditioned");
        // Still rejected when nothing fixes the potential.
        CHECK_INVALID(SphericalLayersCase({{dielectric("shell", 1, eps)}, 1, neumann(0), neumann(1), 0, true}), "no unique solution");
    }

    // Names the importer would rename are rejected.
    CHECK_INVALID(PlanarLayersCase({{dielectric("detectorOxide", 1, 1)}, dirichlet0, dirichlet0, 1, 1, true}), "special meaning");

    // Extreme charges do not overflow; a distance that rounds to 0 in float32 is rejected; the
    // default exclusion radius fits the box.
    HalfSpaceImageCase big({1, 1, std::numeric_limits<int32_t>::min(), 2, 20, 20, HalfSpaceImageCase::Plane::Dirichlet, true});
    CHECK(big.problem().boundary_error_bound > 0);
    GroundedBallImageCase big_ball({5, 1, std::numeric_limits<int32_t>::min(), {1, 0, 0}});
    CHECK(big_ball.u({-2, 0, 0}, 0) < 0);
    CHECK_INVALID(HalfSpaceImageCase({1, 1, -1, 1e-50, 20, 20, HalfSpaceImageCase::Plane::Dirichlet, true}), "0 < distance");
    CHECK_INVALID(DielectricInterfaceCase({1, 4, 1, -1, 1e-50, 20, 20, true}), "0 < distance");
    HalfSpaceImageCase narrow({1, 1, -1, 2, 0.4, 2.2, HalfSpaceImageCase::Plane::Dirichlet, true});
    CHECK(narrow.problem().default_exclusion_radius <= 0.1 + 1e-12);

    // A lone tet without boundary triangles: its outer faces are reported.
    PlanarLayersCase c({{dielectric("a", 1, 1)}, dirichlet(0), dirichlet(1), 1, 1, true});
    MeshProperties tet;
    tet.nodes = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    tet.elements = {{{0, 1, 2, 3}, 0}};
    tet.materials = c.problem().materials;
    tet.neighbours = {MeshProperties::no_neighbours};

    // Strong screening: a shell's formula just inside its inner sphere (a flat facet of a
    // meshed sphere) stays finite.
    SphericalLayersCase strong({{dielectric("core", 2, 3.9), dielectric("skin", 2, 3.9, 1e-5)}, 0, std::nullopt, dirichlet(1), 0, true});
    CHECK(std::isfinite(strong.u({0, 0, 1.9}, 1)) && std::isfinite(strong.grad_u({0, 0, 1.9}, 1)[2]));
    // Its untagged outer faces are reported.
    bool untagged = false;
    for (const auto& m : mesh_mismatches(tet, c)) untagged = untagged || m.find("4 outer tet faces have no boundary condition") != std::string::npos;
    CHECK(untagged);
}

// ---------------------------------------------------------------- error evaluation

// The structured unit cube (cube_mesh) stretched to the box [lo, hi] with the case's materials,
// boundary conditions, charges and screening: `material_of(centroid)` is the case material of
// a tet, `side_condition[side]` the condition on each cube side (x = lo, x = hi, y = lo, ...).
MeshProperties box_mesh(const VerificationCase& c, int n, const Vec3& lo, const Vec3& hi,
                        const std::function<uint16_t(const Vec3&)>& material_of, const std::array<BC, 6>& side_condition) {
    const auto& conditions = c.problem().boundary_conditions;
    std::array<uint16_t, 6> side_bc{};
    for (int side = 0; side < 6; ++side) {
        const BC& want = side_condition[side];
        std::size_t i = 0;
        while (i < conditions.size() && !(conditions[i].type == want.type && conditions[i].value == want.value &&
                                          conditions[i].alpha == want.alpha))
            ++i;
        if (i == conditions.size()) throw std::logic_error("box_mesh: the case has no such condition");
        side_bc[side] = static_cast<uint16_t>(i);
    }
    MeshProperties mesh = cube_mesh(n, side_bc, conditions, c.problem().materials);
    for (auto& p : mesh.nodes)
        for (int d = 0; d < 3; ++d) p[d] = lo[d] + (hi[d] - lo[d]) * p[d];
    for (auto& element : mesh.elements) {
        Vec3 centroid{0, 0, 0};
        for (const uint32_t node : element.node)
            for (int d = 0; d < 3; ++d) centroid[d] += mesh.nodes[node][d] / 4;
        element.material = material_of(centroid);
    }
    mesh.charges = c.problem().charges;
    mesh.screened = c.problem().screened;
    return mesh;
}

// The nodal interpolant of the exact solution (0 where it is not finite, i.e. on a charge).
std::vector<double> interpolate(const MeshProperties& mesh, const VerificationCase& c) {
    std::vector<double> u(mesh.nodes.size(), 0);
    std::vector<bool> done(mesh.nodes.size(), false);
    for (const auto& element : mesh.elements)
        for (const uint32_t n : element.node) {
            if (done[n]) continue;
            done[n] = true;
            const double v = c.u(mesh.nodes[n], c.material_index(mesh.materials[element.material].name));
            u[n] = std::isfinite(v) ? v : 0;
        }
    return u;
}

// The exact solution itself as a SolutionField: what a solution with an analytical part
// (P3M) looks like to the evaluator. Mesh material m is case material m.
class ExactField final : public SolutionField {
public:
    ExactField(const MeshProperties& mesh, const VerificationCase& c) : SolutionField(mesh), c_(c) {}

private:
    FieldValue value_at(uint32_t element, const std::array<double, 4>&, const Vec3& x) const override {
        const std::size_t m = mesh().elements[element].material;
        return {c_.u(x, m), c_.grad_u(x, m)};
    }
    const VerificationCase& c_;
};

// A P1 field that is not finite in one tet (at its quadrature points, or only at its
// vertices), to check that the evaluator rejects it.
class HoleField final : public SolutionField {
public:
    HoleField(const MeshProperties& mesh, const std::vector<double>& u, uint32_t hole, bool vertices_only = false)
        : SolutionField(mesh), p1_(mesh, u), hole_(hole), vertices_only_(vertices_only) {}

private:
    FieldValue value_at(uint32_t element, const std::array<double, 4>& b, const Vec3& x) const override {
        if (element == hole_ && !vertices_only_) return {std::numeric_limits<double>::infinity(), {0, 0, 0}};
        return p1_.evaluate(element, b, x);
    }
    double vertex_value_at(uint32_t element, int vertex) const override {
        if (element == hole_ && vertices_only_) return std::numeric_limits<double>::quiet_NaN();
        return p1_.vertex_value(element, vertex);
    }
    P1NodalField p1_;
    uint32_t     hole_;
    bool         vertices_only_;
};

// A case given by formulas, for exact solutions that no real case has (not finite somewhere,
// or huge). Its mesh check finds no geometry mismatches.
class FormulaCase final : public VerificationCase {
public:
    FormulaCase(std::function<double(const Vec3&)> u, std::function<Vec3(const Vec3&)> grad, double default_radius = 0)
        : u_(std::move(u)), grad_(std::move(grad)) {
        problem_.materials = {{"a", 1, 0, false, std::nullopt}};
        problem_.default_exclusion_radius = default_radius;
    }
    std::string_view name() const override { return "formula"; }

private:
    double exact_u(const Vec3& x, std::size_t) const override { return u_(x); }
    Vec3   exact_grad(const Vec3& x, std::size_t) const override { return grad_(x); }
    std::vector<std::string> geometry_mismatches(const MeshProperties&, const std::vector<std::optional<std::size_t>>&) const override {
        return {};
    }
    std::function<double(const Vec3&)> u_;
    std::function<Vec3(const Vec3&)>   grad_;
};

double reaction_of(const MeshProperties& mesh, uint16_t m) {
    const auto& mat = mesh.materials[m];
    return mesh.screened && mat.screening_length > 0 ? mat.eps_r / (mat.screening_length * mat.screening_length) : 0;
}

// element_energy_squared = eps |grad e|^2 + c e^2 tet by tet, and the same for the exact norms
// (a single-material mesh, or `uniform` false to skip the totals).
// The outputs are self-contained: every Info sum, maximum and count is recomputed from them.
void check_energy_identity(int line, const MeshProperties& mesh, const ErrorEvaluationResult& r, bool uniform) {
    const std::size_t n = mesh.elements.size();
    for (const auto* v : {&r.element_l2_squared, &r.element_h1_squared, &r.element_energy_squared, &r.element_l2_exact_squared,
                          &r.element_h1_exact_squared, &r.element_energy_exact_squared, &r.element_measured_volume})
        check_near(line, static_cast<double>(v->size()), static_cast<double>(n), 0);
    check_near(line, static_cast<double>(r.element_kind.size()), static_cast<double>(n), 0);
    double sums[7] = {0, 0, 0, 0, 0, 0, 0};
    uint64_t excluded = 0, metal = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const uint16_t m = mesh.elements[k].material;
        const double eps = mesh.materials[m].eps_r, c = reaction_of(mesh, m);
        const double expected = eps * r.element_h1_squared[k] + c * r.element_l2_squared[k];
        check_near(line, r.element_energy_squared[k], expected, 1e-12 * (std::abs(expected) + 1e-300));
        const double expected_exact = eps * r.element_h1_exact_squared[k] + c * r.element_l2_exact_squared[k];
        check_near(line, r.element_energy_exact_squared[k], expected_exact, 1e-12 * (std::abs(expected_exact) + 1e-300));
        excluded += r.element_kind[k] == ErrorEvaluationResult::Excluded;
        metal += r.element_kind[k] == ErrorEvaluationResult::Metal;
        sums[0] += r.element_l2_squared[k];
        sums[1] += r.element_h1_squared[k];
        sums[2] += r.element_energy_squared[k];
        sums[3] += r.element_l2_exact_squared[k];
        sums[4] += r.element_h1_exact_squared[k];
        sums[5] += r.element_energy_exact_squared[k];
        sums[6] += r.element_measured_volume[k];
    }
    const double totals[7] = {r.info.l2_error, r.info.h1_error, r.info.energy_error, r.info.l2_exact,
                              r.info.h1_exact, r.info.energy_exact, std::sqrt(r.info.measured_volume)};
    for (int i = 0; i < 7; ++i) check_near(line, sums[i], totals[i] * totals[i], 1e-12 * (sums[i] + 1e-300));
    check_near(line, static_cast<double>(excluded), static_cast<double>(r.info.excluded_elements), 0);
    check_near(line, static_cast<double>(metal), static_cast<double>(r.info.metal_elements), 0);
    double max_error = 0;
    for (const double e : r.node_error)
        if (!std::isnan(e)) max_error = std::max(max_error, std::abs(e));
    check_near(line, max_error, std::max(r.info.max_error, r.info.metal_potential_error), 0);
    if (uniform) {
        const double eps = mesh.materials[0].eps_r, c = reaction_of(mesh, 0);
        check_near(line, r.info.energy_exact * r.info.energy_exact,
                   eps * r.info.h1_exact * r.info.h1_exact + c * r.info.l2_exact * r.info.l2_exact,
                   1e-12 * r.info.energy_exact * r.info.energy_exact);
    }
}
#define CHECK_ENERGY_IDENTITY(mesh, r, uniform) check_energy_identity(__LINE__, mesh, r, uniform)

// ---------------------------------------------------------------- input files and meshes

bool have_gmsh() { return std::system("gmsh --version > /dev/null 2>&1") == 0; }

fs::path write(const fs::path& path, const std::string& text) {
    std::ofstream(path, std::ios::binary) << text;
    return path;
}

// Writes the case's inputs, meshes them with gmsh and imports the mesh.
MeshProperties mesh_case(const VerificationCase& c, const fs::path& dir, const std::string& tag, double h_max,
                         const std::string& extra = "") {
    const CaseInputsResult inputs = make_case_inputs(c);
    const fs::path geo = write(dir / (tag + ".geo"), inputs.geometry);
    const fs::path yaml = write(dir / (tag + ".yaml"), inputs.materials);
    const fs::path cha = write(dir / (tag + ".cha"), inputs.charges);
    const fs::path msh = dir / (tag + ".msh");
    const std::string command = "gmsh -setnumber h_max " + std::to_string(h_max) + " " + extra + " " + geo.string() +
                                " -3 -format msh22 -nt 1 -o " + msh.string() + " > " + (dir / (tag + ".log")).string() + " 2>&1";
    if (std::system(command.c_str()) != 0) throw std::runtime_error("gmsh failed: " + command);
    Importer::Settings settings;
    settings.screened = c.problem().screened;
    const MeshImportResult imported = Importer(settings).import_mesh(
        msh, {yaml}, c.problem().charges.empty() ? std::nullopt : std::optional<fs::path>(cha));
    for (const auto& warning : imported.info.warnings) std::cerr << "  " << tag << ": " << warning << "\n";
    return imported.mesh;
}

void check_matches(int line, const MeshProperties& mesh, const VerificationCase& c) {
    for (const auto& mismatch : mesh_mismatches(mesh, c)) {
        std::cerr << "FAILED line " << line << ": " << mismatch << "\n";
        ++failures;
    }
}
#define CHECK_MATCHES(mesh, c) check_matches(__LINE__, mesh, c)

void test_inputs_without_gmsh() {
    PlanarLayersCase c({{dielectric("a", 1, 3.9, 2), metal("gate", 1, -0.5), dielectric("b", 1, 2)}, dirichlet(0), robin(0.5, 0.1), 2, 3, true});
    const CaseInputsResult inputs = make_case_inputs(c);
    CHECK(inputs.materials.find("name: a\ndielectric:\n    epsilon_r: 3.9\n    screening_length: 2 nm\n") != std::string::npos);
    CHECK(inputs.materials.find("name: gate\nband_structure:\n    model: metal\n") != std::string::npos);
    CHECK(inputs.geometry.find("Physical Volume(\"gate -0.5V\")") != std::string::npos);
    CHECK(inputs.geometry.find("Physical Surface(\"R0.5,0.1\")") != std::string::npos);
    CHECK(inputs.geometry.find("Physical Surface(\"D0\") = {s_y0[], s_y1[], s_z0[], s_z1[]};") != std::string::npos);
    CHECK(inputs.charges.empty() && inputs.info.materials == 3 && inputs.info.case_name == "planar_layers");

    GroundedBallImageCase ball({5, 3.9, -3, {0.1, 0.2, 0.3}});
    const CaseInputsResult b = make_case_inputs(ball);
    CHECK(b.charges.size() == 16);
    float x = 0;
    int32_t q = 0;
    std::memcpy(&x, b.charges.data(), 4);
    std::memcpy(&q, b.charges.data() + 12, 4);
    CHECK(x == 0.1f && q == -3);
    CHECK(b.geometry.find("If (h_charge > 0)") != std::string::npos);
}

void test_meshes(const fs::path& dir) {
    // Every case meshes and imports into a mesh that matches it, a floating metal and a Robin
    // face included; a mesh of another case is caught.
    {
        PlanarLayersCase c({{dielectric("left", 1, 2), metal("plate", 0.5), dielectric("right", 1.5, 5)}, dirichlet(0), robin(0.5, 0.1), 1, 1, true});
        const MeshProperties mesh = mesh_case(c, dir, "planar", 0.3);
        CHECK_MATCHES(mesh, c);
        PlanarLayersCase other({{dielectric("left", 1, 3), metal("plate", 0.5), dielectric("right", 1.5, 5)}, dirichlet(0), robin(0.5, 0.1), 1, 1, true});
        CHECK(!mesh_mismatches(mesh, other).empty());
        CHECK(mesh_mismatches(mesh, other)[0].find("eps_r") != std::string::npos);
    }

    // Swapped boundary conditions, a different layer thickness and a missing boundary triangle
    // are all caught, though the sets of materials and conditions are the same.
    {
        PlanarLayersCase c({{dielectric("a", 1, 2), dielectric("b", 1, 5)}, dirichlet(0), dirichlet(1), 1, 1, true});
        MeshProperties mesh = mesh_case(c, dir, "swap", 0.4);
        CHECK_MATCHES(mesh, c);
        const auto has = [&](const VerificationCase& other, const std::string& text) {
            for (const auto& m : mesh_mismatches(mesh, other))
                if (m.find(text) != std::string::npos) return true;
            return false;
        };
        PlanarLayersCase swapped({{dielectric("a", 1, 2), dielectric("b", 1, 5)}, dirichlet(1), dirichlet(0), 1, 1, true});
        CHECK(has(swapped, "boundary triangles have the wrong condition"));
        PlanarLayersCase thicker({{dielectric("a", 1.2, 2), dielectric("b", 0.8, 5)}, dirichlet(0), dirichlet(1), 1, 1, true});
        CHECK(has(thicker, "tets lie outside the region of their material"));
        PlanarLayersCase wider({{dielectric("a", 1, 2), dielectric("b", 1, 5)}, dirichlet(0), dirichlet(1), 2, 1, true});
        CHECK(has(wider, "do not lie on the boundary of the case"));
        mesh.boundary_elements.pop_back();
        CHECK(has(c, "1 outer tet faces have no boundary condition"));
    }
    // Spheres: a too small ball is caught; uniform AMR refinement (new boundary nodes on
    // flat facets, inside the sphere) still matches; swapped shell conditions are caught.
    {
        SphericalLayersCase big({{dielectric("ball", 10, 3.9, 2)}, 0, std::nullopt, dirichlet(1), 0, true});
        SphericalLayersCase small({{dielectric("ball", 6, 3.9, 2)}, 0, std::nullopt, dirichlet(1), 0, true});
        const MeshProperties mesh = mesh_case(small, dir, "small_ball", 2);
        CHECK_MATCHES(mesh, small);
        bool reach = false, sphere = false;
        for (const auto& m : mesh_mismatches(mesh, big)) {
            reach = reach || m.find("reaches radius") != std::string::npos;
            sphere = sphere || m.find("lies on the sphere of radius 10") != std::string::npos;
        }
        CHECK(reach && sphere);

        SphericalLayersCase shell({{dielectric("shell", 0.5, 3.9)}, 10, dirichlet(0), dirichlet(1), 0, true});
        const MeshProperties coarse = mesh_case(shell, dir, "thin_shell", 3);
        CHECK_MATCHES(coarse, shell);
        std::vector<uint32_t> all(coarse.elements.size());
        for (uint32_t e = 0; e < all.size(); ++e) all[e] = e;
        MeshProperties refined = RedGreenRefinement().refine(coarse, all).mesh;
        refined = RedGreenRefinement().refine(refined, std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7}).mesh;
        CHECK_MATCHES(refined, shell);
        SphericalLayersCase swapped({{dielectric("shell", 0.5, 3.9)}, 10, dirichlet(1), dirichlet(0), 0, true});
        CHECK(!mesh_mismatches(coarse, swapped).empty());
        CHECK(!mesh_mismatches(refined, swapped).empty());
    }
    // Two volumes of one material name with different voltages are both checked.
    {
        PlanarLayersCase c({{dielectric("a", 1, 2), metal("gate", 0.5, 5.0), dielectric("b", 1, 3)}, dirichlet(0), dirichlet(1), 1, 1, true});
        MeshProperties mesh = mesh_case(c, dir, "gate", 0.5);
        CHECK_MATCHES(mesh, c);
        uint16_t index = 0;
        while (mesh.materials[index].name != "gate") ++index;
        MeshProperties::Material other = mesh.materials[index];
        other.voltage = 7.0;
        mesh.materials.push_back(other);
        for (auto& element : mesh.elements)
            if (element.material == index) {
                element.material = static_cast<uint16_t>(mesh.materials.size() - 1);
                break;
            }
        bool voltage = false;
        for (const auto& m : mesh_mismatches(mesh, c)) voltage = voltage || m.find("has voltage 7") != std::string::npos;
        CHECK(voltage);
    }
    // A thin layer still gets every face and volume named.
    {
        PlanarLayersCase c({{dielectric("a", 1, 2), dielectric("film", 1e-3, 5), dielectric("b", 1, 3)}, dirichlet(0), dirichlet(1), 1, 1, true});
        CHECK_MATCHES(mesh_case(c, dir, "thin", 0.3), c);
    }
    // Charges, refinement around them, shells and the image boxes.
    {
        SphericalLayersCase c({{dielectric("core", 2, 3.9, 2), dielectric("shell", 2, 11.7, 2)}, 0, std::nullopt, dirichlet0, -1, true});
        const MeshProperties ball = mesh_case(c, dir, "ball", 0.8);
        CHECK_MATCHES(ball, c);
        // On an imported mesh: the case's default radius excludes the tets around the charge.
        const std::vector<double> u = interpolate(ball, c);
        const ErrorEvaluationResult e = ErrorEvaluator().evaluate(P1NodalField(ball, u), c);
        CHECK(e.exclusion_radius == c.problem().default_exclusion_radius && e.info.excluded_elements > 0);
        CHECK(e.info.warnings.empty() && e.info.energy_error > 0 && e.info.energy_error < e.info.energy_exact);
        CHECK(e.info.max_error < 1e-12);   // the interpolant is exact at the nodes
        // Whole tets are excluded, so a finer mesh measures more of the region near the ball
        // (its measured volume grows) and absolute errors of two meshes are not comparable;
        // the relative energy error, measured on the same region as its exact norm, falls.
        const ErrorEvaluator far({2.0, 4, true});
        const MeshProperties fine = mesh_case(c, dir, "ball_fine", 0.4);
        const std::vector<double> u_fine = interpolate(fine, c);
        const auto coarse_info = far.evaluate(P1NodalField(ball, u), c).info;
        const auto fine_info = far.evaluate(P1NodalField(fine, u_fine), c).info;
        CHECK(fine_info.measured_volume > coarse_info.measured_volume);
        const double ratio = (coarse_info.energy_error / coarse_info.energy_exact) / (fine_info.energy_error / fine_info.energy_exact);
        if (!(ratio > 1.3)) {
            std::cerr << "FAILED: relative energy error fell only by " << ratio << " from h 0.8 to 0.4\n";
            ++failures;
        }
        SphericalLayersCase shell({{dielectric("shell", 3, 3.9)}, 1, robin(0.5, 0), dirichlet(1), 0, true});
        CHECK_MATCHES(mesh_case(shell, dir, "shell", 0.8), shell);
        GroundedBallImageCase g({5, 3.9, -1, {1, 0.5, -0.5}});
        const MeshProperties coarse = mesh_case(g, dir, "image", 1.0);
        const MeshProperties refined = mesh_case(g, dir, "image_refined", 1.0, "-setnumber h_charge 0.2 -setnumber r_fine 0.5 -setnumber r_coarse 2");
        CHECK_MATCHES(refined, g);
        CHECK(refined.nodes.size() > coarse.nodes.size());
        HalfSpaceImageCase h({3.9, 1, -1, 1, 6, 6, HalfSpaceImageCase::Plane::Neumann, true});
        CHECK_MATCHES(mesh_case(h, dir, "half_space", 1.5), h);
        DielectricInterfaceCase i({3.9, 11.7, 1, 1, 1, 6, 6, true});
        CHECK_MATCHES(mesh_case(i, dir, "interface", 1.5), i);
    }
    // Screening off at import is caught.
    {
        PlanarLayersCase c({{dielectric("doped", 1, 11.7, 0.5)}, dirichlet(0), dirichlet(1), 1, 1, true});
        MeshProperties mesh = mesh_case(c, dir, "flag", 0.5);
        mesh.screened = false;
        const auto mismatches = mesh_mismatches(mesh, c);
        CHECK(mismatches.size() == 1 && mismatches[0].find("unscreened") != std::string::npos);
    }
}

void test_error_planar() {
    const ErrorEvaluator evaluator;
    const std::array<BC, 6> ends_robin{dirichlet(0), robin(0.5, 0.1), neumann(0), neumann(0), neumann(0), neumann(0)};

    // A floating metal between two dielectrics: u is piecewise linear with kinks on tet faces,
    // so its interpolant is exact.
    PlanarLayersCase c({{dielectric("left", 0.25, 2), metal("plate", 0.5), dielectric("right", 0.25, 5)}, dirichlet(0), robin(0.5, 0.1), 1, 1, true});
    const auto layer = [](const Vec3& x) -> uint16_t { return x[0] < 0.25 ? 0 : x[0] < 0.75 ? 1 : 2; };
    const MeshProperties mesh = box_mesh(c, 4, {0, 0, 0}, {1, 1, 1}, layer, ends_robin);
    CHECK_MATCHES(mesh, c);
    const std::vector<double> exact = interpolate(mesh, c);
    const ErrorEvaluationResult e = evaluator.evaluate(P1NodalField(mesh, exact), c);
    CHECK(e.info.l2_error < 1e-13 && e.info.h1_error < 1e-12 && e.info.energy_error < 1e-12 && e.info.max_error < 1e-14);
    CHECK(e.info.metal_potential_error < 1e-14 && e.info.metal_elements == 6 * 32);
    CHECK_NEAR(e.info.measured_volume, 0.5, 1e-13);   // the metal is not measured
    CHECK(e.info.l2_exact > 0 && e.info.h1_exact > 0 && e.info.energy_exact > e.info.h1_exact);
    CHECK(e.info.excluded_elements == 0 && e.info.skipped_points == 0 && e.info.warnings.empty());
    CHECK(e.element_l2_squared.size() == mesh.elements.size() && e.element_energy_squared.size() == mesh.elements.size());
    CHECK(e.node_error.size() == mesh.nodes.size());
    for (const double v : e.node_error) CHECK(std::isfinite(v));   // every node is in a measured or metal tet
    CHECK_ENERGY_IDENTITY(mesh, e, false);

    // A constant offset is exactly that error; unscreened, it costs no energy.
    std::vector<double> shifted = exact;
    for (auto& v : shifted) v += 1e-3;
    const ErrorEvaluationResult s = evaluator.evaluate(P1NodalField(mesh, shifted), c);
    CHECK_NEAR(s.info.l2_error, 1e-3 * std::sqrt(0.5), 1e-14);
    CHECK_NEAR(s.info.max_error, 1e-3, 1e-14);
    CHECK_NEAR(s.info.metal_potential_error, 1e-3, 1e-14);
    CHECK(s.info.h1_error < 1e-11 && s.info.energy_error < 1e-11);

    // A screened slab: the energy norm weighs eps |grad e|^2 + c e^2, and the interpolation
    // error converges at second order in L2 and first order in H1 and energy.
    PlanarLayersCase slab({{dielectric("doped", 1, 11.7, 0.5)}, dirichlet(0.3), dirichlet(1.7), 1, 1, true});
    const std::array<BC, 6> ends{dirichlet(0.3), dirichlet(1.7), neumann(0), neumann(0), neumann(0), neumann(0)};
    const auto one = [](const Vec3&) -> uint16_t { return 0; };
    std::vector<ErrorEvaluationResult> runs;
    for (const int n : {4, 8}) {
        const MeshProperties m = box_mesh(slab, n, {0, 0, 0}, {1, 1, 1}, one, ends);
        CHECK_MATCHES(m, slab);
        const std::vector<double> u = interpolate(m, slab);
        runs.push_back(evaluator.evaluate(P1NodalField(m, u), slab));
        CHECK_ENERGY_IDENTITY(m, runs.back(), true);
        // The exact field itself has no error, whatever the quadrature.
        const ErrorEvaluationResult zero = ErrorEvaluator({-1, 7, true}).evaluate(ExactField(m, slab), slab);
        CHECK(zero.info.l2_error == 0 && zero.info.h1_error == 0 && zero.info.energy_error == 0 && zero.info.max_error == 0);
        CHECK_NEAR(zero.info.energy_exact, runs.back().info.energy_exact, 1e-3 * zero.info.energy_exact);
    }
    const double rate_l2 = std::log2(runs[0].info.l2_error / runs[1].info.l2_error);
    const double rate_h1 = std::log2(runs[0].info.h1_error / runs[1].info.h1_error);
    const double rate_energy = std::log2(runs[0].info.energy_error / runs[1].info.energy_error);
    CHECK(rate_l2 > 1.8 && rate_l2 < 2.2);
    CHECK(rate_h1 > 0.9 && rate_h1 < 1.2);
    CHECK(rate_energy > 0.9 && rate_energy < 1.2);

    // Without screening on the mesh the energy is eps |grad e|^2 alone (check_mesh off: the
    // mesh no longer matches the case).
    MeshProperties flat = box_mesh(slab, 4, {0, 0, 0}, {1, 1, 1}, one, ends);
    flat.screened = false;
    const std::vector<double> u4 = interpolate(flat, slab);
    CHECK_INVALID(evaluator.evaluate(P1NodalField(flat, u4), slab), "does not match case 'planar_layers'");
    const ErrorEvaluationResult unscreened = ErrorEvaluator({-1, 4, false}).evaluate(P1NodalField(flat, u4), slab);
    CHECK_NEAR(unscreened.info.energy_error, std::sqrt(11.7) * unscreened.info.h1_error, 1e-12 * unscreened.info.energy_error);
    CHECK_NEAR(unscreened.info.l2_error, runs[0].info.l2_error, 1e-15);

    // A mesh of another case: rejected, unless the check is off and the names still match.
    PlanarLayersCase other({{dielectric("left", 0.25, 3), metal("plate", 0.5), dielectric("right", 0.25, 5)}, dirichlet(0), robin(0.5, 0.1), 1, 1, true});
    CHECK_INVALID(evaluator.evaluate(P1NodalField(mesh, exact), other), "eps_r");
    CHECK(ErrorEvaluator({-1, 4, false}).evaluate(P1NodalField(mesh, exact), other).info.l2_error > 0);
    CHECK_INVALID(ErrorEvaluator({-1, 4, false}).evaluate(P1NodalField(mesh, exact), slab), "which case 'planar_layers' does not have");
}

void test_error_charges() {
    // Half space with a Neumann plane: a box [-4, 4]^2 x [0, 6] with the charge at (0, 0, 2),
    // which is a node of the 6 x 6 x 6 grid.
    HalfSpaceImageCase h({1, 2, -1, 2, 4, 6, HalfSpaceImageCase::Plane::Neumann, true});
    const std::array<BC, 6> sides{dirichlet0, dirichlet0, dirichlet0, dirichlet0, neumann(0), dirichlet0};
    const auto one = [](const Vec3&) -> uint16_t { return 0; };
    const MeshProperties mesh = box_mesh(h, 6, {-4, -4, 0}, {4, 4, 6}, one, sides);
    CHECK_MATCHES(mesh, h);
    const std::vector<double> u = interpolate(mesh, h);
    const P1NodalField field(mesh, u);
    const Vec3 charge = h.problem().charges[0].position;
    uint32_t charge_node = 0;
    while (verification_distance(mesh.nodes[charge_node], charge) > 0) ++charge_node;

    // r0 = 1: exactly the tets MeshLocator::query_sphere finds are left out (as AMR's
    // exclude_radius does), and so are the nodes that only belong to them.
    const ErrorEvaluationResult e1 = ErrorEvaluator({1.0, 4, true}).evaluate(field, h);
    const std::vector<uint32_t> hits = MeshLocator(mesh).query_sphere(charge, 1.0);
    CHECK(e1.exclusion_radius == 1 && e1.info.excluded_elements == hits.size() && !hits.empty());
    std::vector<bool> excluded(mesh.elements.size(), false), measured_node(mesh.nodes.size(), false);
    for (const uint32_t k : hits) excluded[k] = true;
    double measured_volume = 0;
    for (std::size_t k = 0; k < mesh.elements.size(); ++k) {
        if (excluded[k]) {
            CHECK(e1.element_l2_squared[k] == 0 && e1.element_h1_squared[k] == 0 && e1.element_energy_squared[k] == 0);
            continue;
        }
        CHECK(e1.element_l2_squared[k] > 0);
        measured_volume += signed_volume(mesh, mesh.elements[k].node);
        for (const uint32_t n : mesh.elements[k].node) measured_node[n] = true;
    }
    CHECK_NEAR(e1.info.measured_volume, measured_volume, 1e-10);
    for (std::size_t n = 0; n < mesh.nodes.size(); ++n) {
        CHECK(std::isnan(e1.node_error[n]) == !measured_node[n]);
        if (verification_distance(mesh.nodes[n], charge) <= 1) CHECK(std::isnan(e1.node_error[n]));
    }
    CHECK_ENERGY_IDENTITY(mesh, e1, true);
    CHECK(e1.info.skipped_points == 0);
    bool bound = false, divergent = false;
    for (const auto& w : e1.info.warnings) {
        bound = bound || w.find("boundary_error_bound") != std::string::npos;
        divergent = divergent || w.find("no exclusion radius") != std::string::npos;
    }
    CHECK(bound && !divergent);

    // A larger radius measures a subset, so every norm shrinks; the case default is used when
    // none is given.
    const ErrorEvaluationResult e2 = ErrorEvaluator({2.0, 4, true}).evaluate(field, h);
    CHECK(e2.info.excluded_elements > e1.info.excluded_elements && e2.info.measured_volume < e1.info.measured_volume);
    CHECK(e2.info.l2_error <= e1.info.l2_error && e2.info.energy_error <= e1.info.energy_error);
    CHECK(e2.info.energy_exact < e1.info.energy_exact);
    CHECK(ErrorEvaluator().evaluate(field, h).exclusion_radius == h.problem().default_exclusion_radius);

    // r0 = 0: nothing is excluded, the node on the charge is not measured, and the warning
    // says the H1 and energy norms diverge.
    const ErrorEvaluationResult e0 = ErrorEvaluator({0.0, 4, true}).evaluate(field, h);
    CHECK(e0.info.excluded_elements == 0 && std::isnan(e0.node_error[charge_node]));
    CHECK(e0.info.l2_error > e1.info.l2_error && e0.info.energy_exact > e1.info.energy_exact);
    divergent = false;
    for (const auto& w : e0.info.warnings) divergent = divergent || w.find("no exclusion radius") != std::string::npos;
    CHECK(divergent);

    // A computed field that is not finite is an error, at a quadrature point or at a measured
    // node, never skipped as if it were the exact solution's singularity.
    CHECK(!excluded[0]);
    CHECK_INVALID(ErrorEvaluator({1.0, 4, true}).evaluate(HoleField(mesh, u, 0), h), "computed field is not finite at a quadrature point of tet 0");
    CHECK_INVALID(ErrorEvaluator({1.0, 4, true}).evaluate(HoleField(mesh, u, 0, true), h), "computed field is not finite at node");
    CHECK_INVALID(ErrorEvaluator({0.0, 4, true}).evaluate(HoleField(mesh, u, 0), h), "computed field is not finite");

    // Two media: the energy weighs each tet with its own eps and c.
    DielectricInterfaceCase i({1, 4, 2, -1, 2, 4, 3, true});
    const auto side = [](const Vec3& x) -> uint16_t { return x[2] > 0 ? 0 : 1; };
    MeshProperties two = box_mesh(i, 6, {-4, -4, -3}, {4, 4, 3}, side, {dirichlet0, dirichlet0, dirichlet0, dirichlet0, dirichlet0, dirichlet0});
    // box_mesh's material indices are the case's: check that they are named upper / lower.
    CHECK(i.problem().materials[0].name == "upper" && i.problem().materials[1].name == "lower");
    CHECK_MATCHES(two, i);
    const std::vector<double> ui = interpolate(two, i);
    const ErrorEvaluationResult ei = ErrorEvaluator({1.0, 4, true}).evaluate(P1NodalField(two, ui), i);
    CHECK(ei.info.energy_error > 0 && ei.info.excluded_elements > 0);
    CHECK_ENERGY_IDENTITY(two, ei, false);
    const ErrorEvaluationResult exact_i = ErrorEvaluator({1.0, 4, true}).evaluate(ExactField(two, i), i);
    CHECK(exact_i.info.l2_error == 0 && exact_i.info.energy_error == 0 && exact_i.info.energy_exact > 0);
}

void test_error_validation() {
    CHECK_INVALID(ErrorEvaluator(ErrorEvaluator::Settings{-1, 99, true}), "quadrature_degree");
    CHECK_INVALID(ErrorEvaluator(ErrorEvaluator::Settings{std::nan(""), 4, true}), "must be finite");
    CHECK_INVALID(ErrorEvaluator(ErrorEvaluator::Settings{1e200, 4, true}), "overflows");

    PlanarLayersCase c({{dielectric("a", 1, 1)}, dirichlet(0), dirichlet(1), 1, 1, true});
    MeshProperties tet;
    tet.nodes = {{0.1, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    tet.elements = {{{0, 1, 2, 3}, 0}};
    tet.materials = c.problem().materials;
    tet.neighbours = {MeshProperties::no_neighbours};
    const std::vector<double> nan_u{std::nan(""), 0, 0, 0};
    CHECK_INVALID(P1NodalField(tet, nan_u), "non-finite");
    const std::vector<double> short_u{0, 0, 0};
    CHECK_INVALID(P1NodalField(tet, short_u), "3 values for 4 nodes");

    // P1 reproduces a linear function and its gradient exactly.
    std::vector<double> linear;
    for (const auto& p : tet.nodes) linear.push_back(0.5 + 2 * p[0] - 3 * p[1] + 0.25 * p[2]);
    const P1NodalField p1(tet, linear);
    const std::array<double, 4> b{0.1, 0.2, 0.3, 0.4};
    Vec3 x{0, 0, 0};
    for (int i = 0; i < 4; ++i)
        for (int d = 0; d < 3; ++d) x[d] += b[i] * tet.nodes[i][d];
    const FieldValue v = p1.evaluate(0, b, x);
    CHECK_NEAR(v.u, 0.5 + 2 * x[0] - 3 * x[1] + 0.25 * x[2], 1e-14);
    CHECK_NEAR(v.grad_u[0], 2, 1e-13);
    CHECK_NEAR(v.grad_u[1], -3, 1e-13);
    CHECK_NEAR(v.grad_u[2], 0.25, 1e-13);
    CHECK(p1.vertex_value(0, 2) == linear[2] && &p1.mesh() == &tet && &p1.values() == &linear);
    CHECK_INVALID(p1.evaluate(1, b, x), "out of range");
    CHECK_INVALID(p1.vertex_value(0, 4), "vertex must be 0..3");
    // The default vertex_value of a SolutionField evaluates at the vertex.
    CHECK_NEAR(ExactField(tet, c).vertex_value(0, 1), c.u(tet.nodes[1], 0), 0);

    // A bad mesh is rejected even without the mesh check.
    const ErrorEvaluator unchecked({-1, 4, false});
    MeshProperties bad_material = tet;
    bad_material.elements[0].material = 3;
    CHECK_INVALID(unchecked.evaluate(P1NodalField(bad_material, linear), c), "names material 3");
    MeshProperties inverted = tet;
    std::swap(inverted.elements[0].node[0], inverted.elements[0].node[1]);
    CHECK_INVALID(unchecked.evaluate(P1NodalField(inverted, linear), c), "positive volume");
    // A single tet with untagged faces is not the case's mesh.
    CHECK_INVALID(ErrorEvaluator().evaluate(P1NodalField(tet, linear), c), "outer tet faces have no boundary condition");

    // Malformed meshes are rejected before mesh_mismatches reads them, with and without the
    // mesh check, and mesh_mismatches itself throws instead of reading out of range.
    for (const bool check : {true, false}) {
        const ErrorEvaluator evaluator({-1, 4, check});
        MeshProperties m = tet;
        m.boundary_elements = {{{0, 1, 7}, 0}};
        m.boundary_conditions = c.problem().boundary_conditions;
        const P1NodalField bad_node_field(m, linear);
        CHECK_INVALID(evaluator.evaluate(bad_node_field, c), "boundary triangle 0 names node 7");
        m.boundary_elements = {{{0, 1, 2}, 9}};
        const P1NodalField bad_bc_field(m, linear);
        CHECK_INVALID(evaluator.evaluate(bad_bc_field, c), "names boundary condition 9");
        MeshProperties eps = tet;
        eps.materials[0].eps_r = 0;
        const P1NodalField eps_field(eps, linear);
        CHECK_INVALID(evaluator.evaluate(eps_field, c), "finite eps_r > 0");
        MeshProperties screening = tet;
        screening.materials[0].screening_length = -1;
        const P1NodalField screening_field(screening, linear);
        CHECK_INVALID(evaluator.evaluate(screening_field, c), "screening_length >= 0");
        screening.materials[0].screening_length = std::numeric_limits<double>::infinity();
        CHECK_INVALID(evaluator.evaluate(screening_field, c), "screening_length >= 0");
    }
    {
        MeshProperties m = tet;
        m.elements[0].node[2] = 11;
        CHECK_INVALID(mesh_mismatches(m, c), "tet 0 names node 11");
        m = tet;
        m.elements[0].material = 5;
        CHECK_INVALID(mesh_mismatches(m, c), "tet 0 names material 5");
        m = tet;
        m.boundary_elements = {{{0, 1, 4}, 0}};
        m.boundary_conditions = c.problem().boundary_conditions;
        CHECK_INVALID(mesh_mismatches(m, c), "boundary triangle 0 names node 4");
        m.boundary_elements = {{{0, 1, 2}, 3}};
        CHECK_INVALID(mesh_mismatches(m, c), "names boundary condition 3");
        // The spherical check reads the nodes of every tet and triangle too.
        SphericalLayersCase ball({{dielectric("a", 2, 1)}, 0, std::nullopt, dirichlet(1), 0, true});
        m = tet;
        m.elements[0].node[0] = 4;
        CHECK_INVALID(mesh_mismatches(m, ball), "tet 0 names node 4");
    }

    // The exclusion radius is checked after the case default is resolved, also unchecked.
    const auto linear_u = [](const Vec3& x) { return 0.5 + 2 * x[0] - 3 * x[1] + 0.25 * x[2]; };
    const auto linear_grad = [](const Vec3&) { return Vec3{2, -3, 0.25}; };
    for (const double radius : {-1.0, 1e200, std::numeric_limits<double>::infinity()}) {
        FormulaCase f(linear_u, linear_grad, radius);
        CHECK_INVALID(unchecked.evaluate(p1, f), "exclusion radius");
    }
    {
        FormulaCase f(linear_u, linear_grad, 0.25);
        const ErrorEvaluationResult r = unchecked.evaluate(p1, f);
        CHECK(r.exclusion_radius == 0.25 && r.info.l2_error < 1e-15 && r.info.excluded_elements == 0);
        CHECK_ENERGY_IDENTITY(tet, r, true);
    }

    // The exact solution not finite: skipped (and its weight not measured) only without an
    // exclusion radius; with one, it is a bug in the case, not a charge.
    {
        FormulaCase nan_inside([&](const Vec3& x) { return x[0] > 0.3 ? std::nan("") : linear_u(x); }, linear_grad);
        CHECK_THROWS(std::runtime_error, ErrorEvaluator({0.5, 4, false}).evaluate(p1, nan_inside), "exact solution is not finite");
        const ErrorEvaluationResult r = ErrorEvaluator({0.0, 4, false}).evaluate(p1, nan_inside);
        CHECK(r.info.skipped_points > 0 && r.info.skipped_points < tet_rule(4).size());
        CHECK(r.info.measured_volume > 0 && r.info.measured_volume < signed_volume(tet, tet.elements[0].node));
        CHECK(std::isnan(r.node_error[1]) && !std::isnan(r.node_error[2]));   // node 1 is at x = 1
        CHECK_ENERGY_IDENTITY(tet, r, true);
    }

    // Norms that overflow are an error, never an infinite (JSON null) result.
    {
        FormulaCase huge([](const Vec3&) { return 1e200; }, [](const Vec3&) { return Vec3{0, 0, 0}; });
        CHECK_THROWS(std::overflow_error, unchecked.evaluate(p1, huge), "overflows");
        FormulaCase steep([](const Vec3&) { return 0.0; }, [](const Vec3&) { return Vec3{1e160, 0, 0}; });
        CHECK_THROWS(std::overflow_error, unchecked.evaluate(p1, steep), "overflows");
    }
}

// Quadrature points exactly on the charge (r0 = 0) are skipped, and the measured volume is the
// weight of the points that were measured, not the whole tet.
void test_error_skipped_points() {
    SphericalLayersCase ball({{dielectric("ball", 10, 3.9, 2)}, 0, std::nullopt, dirichlet(1), -1, true});
    MeshProperties tet;
    tet.nodes = {{1, 1, 1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, 1}};   // centroid exactly at the charge
    tet.elements = {{{0, 1, 2, 3}, 0}};
    tet.materials = ball.problem().materials;
    tet.neighbours = {MeshProperties::no_neighbours};
    const std::vector<double> u = interpolate(tet, ball);
    const P1NodalField field(tet, u);
    const auto rule = tet_rule(7);   // has a point at the centroid
    double centroid_weight = 0;
    for (const auto& q : rule)
        if (q.barycentric == std::array<double, 4>{0.25, 0.25, 0.25, 0.25}) centroid_weight = q.weight;
    CHECK(centroid_weight > 0);
    const ErrorEvaluationResult r = ErrorEvaluator({0.0, 7, false}).evaluate(field, ball);
    const double volume = signed_volume(tet, tet.elements[0].node);
    CHECK(r.info.skipped_points == 1);
    CHECK_NEAR(r.info.measured_volume, (1 - centroid_weight) * volume, 1e-14);
    CHECK_NEAR(r.element_measured_volume[0], r.info.measured_volume, 0);
    CHECK(std::isfinite(r.info.l2_error) && std::isfinite(r.info.energy_exact));
    CHECK_ENERGY_IDENTITY(tet, r, true);
    // The case default (1 nm) excludes the tet as a whole.
    const ErrorEvaluationResult d = ErrorEvaluator({-1, 7, false}).evaluate(field, ball);
    CHECK(d.exclusion_radius == 1 && d.info.excluded_elements == 1 && d.info.measured_volume == 0);
    CHECK(d.element_kind[0] == ErrorEvaluationResult::Excluded);
}

int main() {
    const fs::path dir = fs::temp_directory_path() / "poisson_test_verification";
    fs::create_directories(dir);
    try {
        test_planar();
        test_spherical();
        test_layer_extension();
        test_images();
        test_regressions();
        test_inputs_without_gmsh();
        test_error_planar();
        test_error_charges();
        test_error_validation();
        test_error_skipped_points();
        if (have_gmsh()) test_meshes(dir);
        else std::cout << "gmsh not found: skipping the mesh tests\n";
    } catch (const std::exception& error) {
        std::cerr << "FAILED: unexpected exception: " << error.what() << "\n";
        ++failures;
    }
    if (failures == 0) std::cout << "all tests passed\n";
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
