"""Stage definitions and thin wrappers around per-stage C++ CLI binaries."""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .cache import Artifact, Cache, CacheMode, file_signature, normalize_cache_mode
from .hashing import blake3_json
from .records import register_record

if TYPE_CHECKING:
    from .driver import RunContext

_LDD_LINE_RE = re.compile(r"^\s*(\S+)\s+=>\s+(\S+)\s+\(0x[0-9a-fA-F]+\)\s*$")
_NEEDED_RE = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")

# OS base libraries (glibc and the dynamic linker) live on each node's local OS image and can
# differ by patch level between login and compute nodes (issue #3). Skip them by default while
# still tracking module/compiler libraries (HDF5, libstdc++, libgcc_s, libgmsh, ...).
_OS_BASE_LIB_PREFIXES = (
    "libc.so",
    "libm.so",
    "libmvec.so",
    "libpthread.so",
    "librt.so",
    "libdl.so",
    "libresolv.so",
    "libutil.so",
    "libnsl.so",
    "libanl.so",
    "libcrypt.so",
    "ld-linux",
    "linux-vdso.so",
)


def _is_os_base_lib(soname: str) -> bool:
    return any(soname.startswith(prefix) for prefix in _OS_BASE_LIB_PREFIXES)


@functools.lru_cache(maxsize=256)
def _shared_library_deps_for(path: str, _signature: tuple[str, int, int, int, int]) -> tuple[tuple[str, str], ...]:
    ldd = shutil.which("ldd")
    if ldd is None:
        return ()
    try:
        proc = subprocess.run([ldd, path], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return ()
    if proc.returncode != 0:
        return ()  # Static binary or interpreted script: nothing to track.
    resolved: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        m = _LDD_LINE_RE.match(line)
        if m:
            resolved[m.group(1)] = m.group(2)

    needed: list[str] | None = None
    readelf = shutil.which("readelf")
    if readelf is not None:
        try:
            dyn = subprocess.run([readelf, "-d", path], capture_output=True, text=True, timeout=30, check=False)
            if dyn.returncode == 0:
                needed = _NEEDED_RE.findall(dyn.stdout)
        except (OSError, subprocess.SubprocessError):
            needed = None
    names = needed if needed is not None else sorted(resolved)
    return tuple((name, resolved[name]) for name in sorted(set(names)) if name in resolved)


def shared_library_deps(path: Path | str, *, include_os_libs: bool = False) -> list[tuple[str, Path]]:
    """Return `(soname, resolved_path)` for the shared libraries an ELF executable links directly.

    Uses `readelf -d` (direct `NEEDED` entries) resolved through `ldd`; falls back to every library
    `ldd` lists if `readelf` is unavailable. Skips OS base libraries (`libc`, `libm`, `ld-linux`,
    `libpthread`, ...) by default so nodes at different OS patch levels share a cache while
    module/compiler libraries (HDF5, `libstdc++`, `libgcc_s`) are still tracked; pass
    `include_os_libs=True` to include them. Returns `[]` for scripts, static binaries, or
    non-Linux hosts without `ldd`. Memoized per file signature, so rebuilding the binary re-scans it.
    """
    p = Path(path).resolve()
    deps = _shared_library_deps_for(str(p), file_signature(p))
    return [(name, Path(lib)) for name, lib in deps if include_os_libs or not _is_os_base_lib(name)]


def resolve_binary(name: str, build_dir: Path | str | None = None) -> Path:
    """Locate a compiled stage binary in `build_dir`, `POISSON_BUILD_DIR`, or `<repo>/build`."""
    p = Path(name)
    if p.is_file():
        return p.resolve()

    search_dirs: list[Path] = []
    if build_dir is not None:
        search_dirs.append(Path(build_dir))
    env_dir = os.environ.get("POISSON_BUILD_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))

    repo_root = Path(__file__).resolve().parents[2]
    search_dirs.extend([repo_root / "build", repo_root / "build/Release", repo_root / "build/Debug"])

    for directory in search_dirs:
        candidate = directory / name
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"Stage binary '{name}' not found. Build the project with CMake or set POISSON_BUILD_DIR. "
        f"Searched: {searched}"
    )


@dataclass(frozen=True)
class StageCall:
    """Resolved paths and parameters passed to a Stage's `build_command` callback."""

    executable: Path | None
    inputs: dict[str, Artifact | list[Artifact]]
    outputs: dict[str, Path]
    info_path: Path
    settings: dict[str, Any]
    config_path: Path | None = None


@dataclass
class Stage:
    """Describes a cacheable pipeline stage backed by a CLI binary or script."""

    name: str
    build_command: Callable[[StageCall], list[str]]
    executable: Path | None = None
    output_specs: dict[str, str] = field(default_factory=lambda: {"out": ".h5"})
    code_files: list[Path] = field(default_factory=list)
    version: str | None = None
    ignore_binary_hash: bool = False
    default_cache: CacheMode | str | bool = CacheMode.USE
    uses_config_file: bool = False
    track_shared_libs: bool = True
    hash_executable: bool = True
    normalize_settings: bool = True

    def __post_init__(self) -> None:
        self.default_cache = normalize_cache_mode(self.default_cache)

    @classmethod
    def from_cli(
        cls,
        name: str,
        *,
        binary: Path | str,
        input_flags: Mapping[str, str] = (),  # type: ignore[assignment]
        setting_flags: Mapping[str, str] = (),  # type: ignore[assignment]
        config_flag: str | None = None,
        output_flags: Mapping[str, str] | None = None,
        output_specs: Mapping[str, str] | None = None,
        info_flag: str | None = "--info-out",
        extra_args: list[str] | tuple[str, ...] = (),
        build_dir: Path | str | None = None,
        code_files: list[Path] | None = None,
        version: str | None = None,
        ignore_binary_hash: bool = False,
        default_cache: CacheMode | str | bool = CacheMode.USE,
        track_shared_libs: bool = True,
    ) -> Stage:
        """Declaratively register a CLI stage without writing a custom `build_command` lambda.

        - `input_flags`: maps input slot name -> CLI flag (list inputs repeat the flag).
        - `setting_flags`: maps flat scalar setting name -> CLI flag (optional).
        - `config_flag`: if set (e.g. `"--config"`), writes the entire nested `settings` dict
          to a temporary JSON file and passes `[config_flag, <path>]` — ideal for stages with
          many nested component options like AMR or `PoissonDriver`.
        - `track_shared_libs`: also hash the shared libraries the binary links directly (HDF5,
          libstdc++, ...) into the code hash, so a library upgrade invalidates this stage.
        """
        exe = resolve_binary(str(binary), build_dir=build_dir)
        in_map = dict(input_flags)
        set_map = dict(setting_flags)
        out_specs = dict(output_specs) if output_specs is not None else {"out": ".h5"}
        out_flags = dict(output_flags) if output_flags is not None else {k: f"--{k}" for k in out_specs}
        static_args = list(extra_args)

        def build_cmd(call: StageCall) -> list[str]:
            cmd = [str(call.executable), *static_args]
            for in_name, flag in in_map.items():
                val = call.inputs.get(in_name)
                if val is None:
                    continue
                if isinstance(val, list):
                    for art in val:
                        cmd.extend([flag, str(art.path)])
                else:
                    cmd.extend([flag, str(val.path)])

            if config_flag is not None:
                if call.config_path is None:
                    raise RuntimeError(f"Stage '{name}' expects a config_path for {config_flag}")
                cmd.extend([config_flag, str(call.config_path)])

            for set_name, flag in set_map.items():
                if set_name not in call.settings or call.settings[set_name] is None:
                    continue
                v = call.settings[set_name]
                if isinstance(v, bool):
                    cmd.extend([flag, "true" if v else "false"])
                else:
                    cmd.extend([flag, str(v)])

            for out_name, flag in out_flags.items():
                cmd.extend([flag, str(call.outputs[out_name])])

            if info_flag is not None:
                cmd.extend([info_flag, str(call.info_path)])
            return cmd

        spec_hash = blake3_json(
            {
                "in": in_map,
                "set": set_map,
                "cfg": config_flag,
                "out": out_flags,
                "info": info_flag,
                "extra": static_args,
            }
        )[:16]
        spec_version = f"{version}:{spec_hash}" if version else spec_hash

        return cls(
            name=name,
            executable=exe,
            output_specs=out_specs,
            code_files=list(code_files) if code_files is not None else [],
            version=spec_version,
            ignore_binary_hash=ignore_binary_hash,
            default_cache=default_cache,
            uses_config_file=config_flag is not None,
            track_shared_libs=track_shared_libs,
            build_command=build_cmd,
        )

    def tracked_code_files(self) -> list[Path]:
        """Return deduplicated resolved paths of all binaries/scripts hashed for this stage."""
        if self.ignore_binary_hash:
            return []
        files: list[Path] = []
        if self.executable is not None and self.hash_executable:
            files.append(Path(self.executable))
        files.extend(Path(f) for f in self.code_files)
        seen: set[Path] = set()
        unique: list[Path] = []
        for f in files:
            rp = f.resolve()
            if rp not in seen:
                seen.add(rp)
                unique.append(rp)
        return unique

    def tracked_shared_libs(self) -> list[tuple[str, Path]]:
        """Shared libraries linked directly by the stage executable (empty if not tracked)."""
        if self.ignore_binary_hash or not self.track_shared_libs or self.executable is None:
            return []
        return shared_library_deps(self.executable)

    def compute_code_hash(self, cache: Cache) -> str:
        """Hash the stage's binary, its directly linked shared libraries, code_files, and version."""
        parts: dict[str, Any] = {}
        if self.version is not None:
            parts["version"] = self.version
        if not self.ignore_binary_hash:
            parts["files"] = [cache.hash_file(f) for f in self.tracked_code_files()]
            libs = self.tracked_shared_libs()
            if libs:
                # Keyed by soname (not install path) so identical libraries in different prefixes match.
                parts["shared_libs"] = [[name, cache.hash_file(lib)] for name, lib in libs]
        return blake3_json(parts)


def make_import_mesh_stage(build_dir: Path | str | None = None) -> Stage:
    """Create the Stage for `poisson_import --mesh ...` -> `MeshProperties` `.h5`."""
    stage = Stage.from_cli(
        name="import_mesh",
        binary="poisson_import",
        input_flags={"mesh": "--mesh", "materials": "--material", "charges": "--charges"},
        setting_flags={"screening": "--screening"},
        output_flags={"out": "--out"},
        output_specs={"out": ".h5"},
        info_flag="--info-out",
        build_dir=build_dir,
        version="import_mesh_v2",
    )
    base_build = stage.build_command

    def build_cmd(call: StageCall) -> list[str]:
        charges = call.inputs.get("charges")
        if (
            call.settings.get("ignore_empty_charges")
            and isinstance(charges, Artifact)
            and charges.size_bytes == 0
        ):
            filtered_inputs = {k: v for k, v in call.inputs.items() if k != "charges"}
            call = StageCall(
                executable=call.executable,
                inputs=filtered_inputs,
                outputs=call.outputs,
                info_path=call.info_path,
                settings=call.settings,
                config_path=call.config_path,
            )
        return base_build(call)

    stage.build_command = build_cmd
    return stage


def make_import_free_charges_stage(build_dir: Path | str | None = None) -> Stage:
    """Create the Stage for `poisson_import --primaries ...` -> `FreeCharges` `.h5`."""
    return Stage.from_cli(
        name="import_free_charges",
        binary="poisson_import",
        input_flags={"primaries": "--primaries"},
        output_flags={"out": "--out"},
        output_specs={"out": ".h5"},
        info_flag="--info-out",
        build_dir=build_dir,
        version="import_free_charges_v1",
    )


def make_adapt_stage(build_dir: Path | str | None = None) -> Stage:
    """Create the Stage for one `poisson_adapt` cycle.

    Inputs `mesh`, `solution`, optional `state` (the previous cycle's state); outputs `mesh`
    (refined, or the input mesh when not adapted), `parents` (identity when not adapted),
    `state` (for the next cycle), `eta` (per-tet indicators of the input mesh), and `marked`
    (sorted input tet indices chosen by marking; empty when not marked).
    """
    return Stage.from_cli(
        name="adapt_mesh",
        binary="poisson_adapt",
        input_flags={"mesh": "--mesh", "solution": "--solution", "state": "--state"},
        config_flag="--config",
        output_flags={
            "mesh": "--out",
            "parents": "--parents-out",
            "state": "--state-out",
            "eta": "--eta-out",
            "marked": "--marked-out",
        },
        output_specs={"mesh": ".h5", "parents": ".h5", "state": ".h5", "eta": ".h5", "marked": ".h5"},
        info_flag="--info-out",
        build_dir=build_dir,
        version="adapt_mesh_v3",
    )


# ---------------------------------------------------------------------------------------------
# Project stage helpers. Each takes the active `RunContext` and forwards any extra keyword
# options (`cache`, `use_cache`, `repeats`, `warmup`, `env`, `resources`) to `run.run_stage`.
# Adding a new pipeline stage means adding a `make_*_stage` factory and a helper here; the
# generic driver does not need to change.
# ---------------------------------------------------------------------------------------------


def import_mesh(
    run: RunContext,
    mesh_file: Artifact | str | os.PathLike[str],
    *,
    materials: Sequence[Artifact | str | os.PathLike[str]] = (),
    charges: Artifact | str | os.PathLike[str] | None = None,
    screening: bool = True,
    ignore_empty_charges: bool = False,
    **options: Any,
) -> Artifact:
    """Run the cached `poisson_import --mesh` stage and return the `MeshProperties` Artifact.

    `screening=False` imports the mesh unscreened (`MeshProperties::screened = false`), so the
    screened term is dropped even where a material has a screening length.
    """
    stage = run.get_stage("import_mesh", make_import_mesh_stage)

    mat_pairs = []
    for m in materials:
        art = m if isinstance(m, Artifact) else run.raw_file(m, name="material")
        parser_mode = "mat" if art.path.suffix == ".mat" else "yaml"
        mat_pairs.append((art.content_id, parser_mode, art.path.name, art))
    # Order-independent request key: the importer treats materials as a set.
    mat_pairs.sort(key=lambda item: (item[0], item[1], item[2]))

    inputs: dict[str, Any] = {"mesh": mesh_file}
    settings: dict[str, Any] = {"screening": "on" if screening else "off"}
    if mat_pairs:
        inputs["materials"] = [item[3] for item in mat_pairs]
        settings["material_formats"] = [item[1] for item in mat_pairs]
    if charges is not None:
        inputs["charges"] = charges
    if ignore_empty_charges:
        settings["ignore_empty_charges"] = True

    result = run.run_stage(stage, inputs=inputs, settings=settings, **options)
    assert isinstance(result, Artifact)
    return result


def import_free_charges(
    run: RunContext,
    primaries_file: Artifact | str | os.PathLike[str],
    **options: Any,
) -> Artifact:
    """Run the cached `poisson_import --primaries` stage and return the `FreeCharges` Artifact."""
    stage = run.get_stage("import_free_charges", make_import_free_charges_stage)
    result = run.run_stage(stage, inputs={"primaries": primaries_file}, **options)
    assert isinstance(result, Artifact)
    return result


def adapt_estimated_error(info: Mapping[str, Any] | None) -> float | None:
    """Read the input mesh's aggregate estimate from a poisson_adapt info sidecar.

    Older sidecars store it in the estimate stage's total metric. An explicit
    null means estimation was skipped.
    """
    if not info:
        return None
    if "estimated_error" in info:
        value = info["estimated_error"]
    else:
        stages = info.get("stages") or ()
        value = next(((s.get("metrics") or {}).get("total") for s in stages if s.get("stage") == "estimate"), None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def adapt_mesh(
    run: RunContext,
    mesh: Artifact | str | os.PathLike[str],
    solution: Artifact | str | os.PathLike[str],
    *,
    config: Mapping[str, Any],
    state: Artifact | str | os.PathLike[str] | None = None,
    **options: Any,
) -> dict[str, Artifact]:
    """Run one cached `poisson_adapt` cycle.

    Returns `{"mesh", "parents", "state", "eta", "marked"}` (see `make_adapt_stage`). Chain cycles by
    passing the previous result's `mesh` and `state`; omit `state` for an imported mesh. The
    status (`adapted` / `converged` / `limit_reached` / `unchanged`) is `result["mesh"].info["status"]`.
    """
    stage = run.get_stage("adapt_mesh", make_adapt_stage)
    inputs: dict[str, Any] = {"mesh": mesh, "solution": solution}
    if state is not None:
        inputs["state"] = state
    result = run.run_stage(stage, inputs=inputs, settings=config, **options)
    assert isinstance(result, dict)
    return result


# ---------------------------------------------------------------------------------------------
# Verification: the mesh of a case with a known exact solution, case inputs -> gmsh -> import
# (src/verification/architecture.md). A case is anything with `spec()` (the `{"name",
# "params"}` JSON the C++ stage reads) and `screened`, normally a `poisson_runner.Case`.
# Comparing a solution with the exact solution waits for the Solution format.
# ---------------------------------------------------------------------------------------------


def make_case_inputs_stage(build_dir: Path | str | None = None) -> Stage:
    """`poisson_case` input mode: outputs `geometry` (.geo), `materials` (.yaml), `charges` (.cha)."""
    return Stage.from_cli(
        name="case_inputs",
        binary="poisson_case",
        config_flag="--config",
        output_flags={"geometry": "--geo-out", "materials": "--materials-out", "charges": "--charges-out"},
        output_specs={"geometry": ".geo", "materials": ".yaml", "charges": ".cha"},
        info_flag="--info-out",
        build_dir=build_dir,
        version="case_inputs_v1",
    )


GMSH_ALGORITHMS = ("del3d", "front3d", "hxt", "mmg3d", "initial3d")

# .geo commands that read other files. The cache hashes only the .geo itself, so a script
# that loads anything else could be served a stale mesh.
_GEO_EXTERNAL_RE = re.compile(r"\b(Include|Merge|ShapeFromFile|System|SystemCall|OnelabRun|Background\s+Mesh)\b")


def _geo_code(text: str) -> str:
    """The .geo text with comments and string literals blanked out (a `//` inside a string is not a comment)."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(" ")
            i = j + 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            out.append(" ")
            i = n if j < 0 else j + 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _check_self_contained_geo(path: Path) -> None:
    text = _geo_code(path.read_text(encoding="utf-8", errors="replace"))
    match = _GEO_EXTERNAL_RE.search(text)
    if match:
        raise ValueError(
            f"{path}: the .geo uses '{match.group(1)}', which reads another file; gmsh_mesh caches by the .geo "
            "text alone, so it only accepts self-contained scripts"
        )


def make_gmsh_stage(build_dir: Path | str | None = None) -> Stage:
    """Mesh a `.geo` script with the system `gmsh` into a Gmsh 2.2 ASCII `.msh` (the importer's format).

    Always first order, single-threaded (`-nt 1`, so the same input gives the same mesh) and
    `-format msh22`. Settings: `h_max`, `h_min`, `h_charge`, `r_fine`, `r_coarse` (set as .geo
    constants with `-setnumber`), `algorithm` (`-algo`), `optimize` (`-optimize`),
    `optimize_netgen` (`-optimize_netgen`), `random_factor` (`-rand`).
    """
    del build_dir   # gmsh is a system binary
    gmsh = shutil.which("gmsh")
    if gmsh is None:
        raise FileNotFoundError("gmsh not found on PATH; it is needed to mesh verification cases")

    def build(call: StageCall) -> list[str]:
        s = call.settings
        cmd = [str(call.executable)]
        for name in ("h_max", "h_min", "h_charge", "r_fine", "r_coarse"):
            if s.get(name) is not None:
                cmd += ["-setnumber", name, repr(float(s[name]))]
        cmd.append(str(call.inputs["geometry"].path))   # type: ignore[union-attr]
        cmd += ["-3", "-format", "msh22", "-order", "1", "-nt", "1"]
        if s.get("algorithm") is not None:
            cmd += ["-algo", str(s["algorithm"])]
        if s.get("optimize"):
            cmd.append("-optimize")
        if s.get("optimize_netgen"):
            cmd.append("-optimize_netgen")
        if s.get("random_factor") is not None:
            cmd += ["-rand", repr(float(s["random_factor"]))]
        cmd += ["-o", str(call.outputs["out"])]
        return cmd

    return Stage(
        name="gmsh",
        build_command=build,
        executable=Path(gmsh).resolve(),
        output_specs={"out": ".msh"},
        version="gmsh_v1",
    )


def case_inputs(run: RunContext, case: Any, **options: Any) -> dict[str, Artifact]:
    """Run `poisson_case` for `case`: returns `{"geometry", "materials", "charges"}`."""
    stage = run.get_stage("case_inputs", make_case_inputs_stage)
    result = run.run_stage(stage, settings={"case": case.spec()}, **options)
    assert isinstance(result, dict)
    return result


def gmsh_mesh(
    run: RunContext,
    geometry: Artifact | str | os.PathLike[str],
    *,
    h_max: float = 1.0,
    h_min: float | None = None,
    h_charge: float | None = None,
    r_fine: float | None = None,
    r_coarse: float | None = None,
    algorithm: str | None = None,
    optimize: bool = False,
    optimize_netgen: bool = False,
    random_factor: float | None = None,
    **options: Any,
) -> Artifact:
    """Mesh a `.geo` with gmsh (see `make_gmsh_stage`); returns the `.msh` Artifact.

    The `.geo` must be self-contained (no `Include`, `Merge`, ...), since only its own text is
    hashed into the cache key.

    `h_charge` > 0 makes the mesh finer around the case's charges: `h_charge` within `r_fine`
    of a charge, growing to `h_max` at `r_coarse` (which must then exceed `r_fine`).
    """
    if not h_max > 0:
        raise ValueError("h_max must be positive")
    if h_charge is not None and h_charge > 0:
        if r_fine is None or r_coarse is None or not 0 <= r_fine < r_coarse:
            raise ValueError("h_charge needs 0 <= r_fine < r_coarse")
        if h_charge > h_max:
            raise ValueError("h_charge must not exceed h_max")
    if algorithm is not None and algorithm not in GMSH_ALGORITHMS:
        raise ValueError(f"algorithm must be one of {GMSH_ALGORITHMS}, not {algorithm!r}")
    geo = geometry.path if isinstance(geometry, Artifact) else Path(geometry)
    if not (isinstance(geometry, Artifact) and geometry.content_id.startswith("dryrun:")):
        _check_self_contained_geo(geo)
    stage = run.get_stage("gmsh", make_gmsh_stage)
    settings: dict[str, Any] = {
        "h_max": h_max,
        "h_min": h_min,
        "h_charge": h_charge,
        "r_fine": r_fine,
        "r_coarse": r_coarse,
        "algorithm": algorithm,
        "optimize": optimize,
        "optimize_netgen": optimize_netgen,
        "random_factor": random_factor,
    }
    settings = {k: v for k, v in settings.items() if v is not None and v is not False}
    result = run.run_stage(stage, inputs={"geometry": geometry}, settings=settings, **options)
    assert isinstance(result, Artifact)
    return result


def case_mesh(run: RunContext, case: Any, **mesh_options: Any) -> Artifact:
    """The imported `MeshProperties` of `case`: `poisson_case` -> gmsh -> `import_mesh`.

    `mesh_options` go to `gmsh_mesh` (`h_max`, `h_charge`, `algorithm`, ...). Screening is
    imported as the case says (`case.screened`).
    """
    inputs = case_inputs(run, case)
    msh = gmsh_mesh(run, inputs["geometry"], **mesh_options)
    # Keep `charges` in the stage inputs unconditionally so cold DAG planning and real task
    # execution have identical input slots; empty `.cha` files are omitted from the CLI command.
    return import_mesh(
        run,
        msh,
        materials=[inputs["materials"]],
        charges=inputs["charges"],
        screening=case.screened,
        ignore_empty_charges=True,
    )


# ---------------------------------------------------------------------------------------------
# Analysis stages: mesh statistics (poisson_mesh_stats) and the error of a solution against a
# verification case (poisson_diff). They read stage outputs and never feed back into a solve,
# so `evaluate(saved, ...)` can run them long after the sweep (poisson_runner.analysis).
# ---------------------------------------------------------------------------------------------


def make_mesh_stats_stage(build_dir: Path | str | None = None) -> Stage:
    """`poisson_mesh_stats`: output `out` (.h5, per-tet mean ratio); the summary is in its info."""
    return Stage.from_cli(
        name="mesh_stats",
        binary="poisson_mesh_stats",
        input_flags={"mesh": "--mesh"},
        output_flags={"out": "--out"},
        output_specs={"out": ".h5"},
        info_flag="--info-out",
        build_dir=build_dir,
        version="mesh_stats_v1",
    )


def make_diff_stage(build_dir: Path | str | None = None) -> Stage:
    """`poisson_diff`: inputs `mesh`, `solution` (a NodalField); output `out` (.h5, per-tet and per-node errors).

    The norms (`l2_error`, `energy_error`, ...) are in its info.
    """
    return Stage.from_cli(
        name="diff_solution",
        binary="poisson_diff",
        input_flags={"mesh": "--mesh", "solution": "--solution"},
        config_flag="--config",
        output_flags={"out": "--out"},
        output_specs={"out": ".h5"},
        info_flag="--info-out",
        build_dir=build_dir,
        version="diff_solution_v1",
    )


def mesh_stats(run: RunContext, mesh: Artifact | str | os.PathLike[str], **options: Any) -> Artifact:
    """Shape and size statistics of `mesh` (`poisson_mesh_stats`).

    The returned Artifact's `info` holds `n_nodes`, `n_elements`, `mean_ratio_min`,
    `mean_ratio_p05`, `mean_ratio_median`, `mean_ratio_mean`, `volume_min`, `volume_max`,
    `volume_total`, `h_min`, `h_max`; the file (`MeshQuality`) holds the per-tet mean ratio,
    volume and diameter, from which every summary can be recomputed.
    """
    stage = run.get_stage("mesh_stats", make_mesh_stats_stage)
    result = run.run_stage(stage, inputs={"mesh": mesh}, **options)
    assert isinstance(result, Artifact)
    return result


DIFF_DEFAULT_QUADRATURE_DEGREE = 4
"""`ErrorEvaluator::Settings::quadrature_degree`'s default (poisson_diff without the key)."""


def diff_solution(
    run: RunContext,
    mesh: Artifact | str | os.PathLike[str],
    solution: Artifact | str | os.PathLike[str],
    case: Any,
    *,
    exclusion_radius: float | None = None,
    quadrature_degree: int | None = None,
    check_mesh: bool = True,
    **options: Any,
) -> Artifact:
    """The error of a nodal `solution` on `mesh` against the exact solution of `case` (`poisson_diff`).

    `exclusion_radius` (nm, >= 0) leaves out every tet that intersects the closed ball of that
    radius around a charge, like AMR's `exclude_radius` rule; `None` uses the case's default.
    `quadrature_degree` defaults to 4 (`None` and 4 give the same request key, so the cache
    entry is shared). With `check_mesh` (default) a mesh that is not the
    case's mesh is an error. The returned Artifact's `info` holds `l2_error`, `h1_error`,
    `energy_error`, their exact norms, `max_error`, `measured_volume`, `excluded_elements`, ...
    """
    settings: dict[str, Any] = {"case": case.spec()}
    if exclusion_radius is not None:
        r = float(exclusion_radius)
        if not (r >= 0 and r < float("inf")):
            raise ValueError(f"exclusion_radius must be finite and >= 0, got {exclusion_radius!r}")
        settings["exclusion_radius"] = r
    if quadrature_degree is not None:
        if isinstance(quadrature_degree, bool) or not isinstance(quadrature_degree, int) or not 0 <= quadrature_degree <= 20:
            raise ValueError(f"quadrature_degree must be an int in [0, 20], got {quadrature_degree!r}")
        if quadrature_degree != DIFF_DEFAULT_QUADRATURE_DEGREE:   # the default is left out of the request key
            settings["quadrature_degree"] = quadrature_degree
    if not check_mesh:
        settings["check_mesh"] = False
    stage = run.get_stage("diff_solution", make_diff_stage)
    result = run.run_stage(stage, inputs={"mesh": mesh, "solution": solution}, settings=settings, **options)
    assert isinstance(result, Artifact)
    return result


# ---------------------------------------------------------------------------------------------
# The AMR loop: solve -> (stop after the last solve) -> adapt, recorded cycle by cycle.
# ---------------------------------------------------------------------------------------------


@register_record("amr_cycle")
@dataclass(frozen=True)
class AmrCycle:
    """One cycle of `amr_loop`: the mesh, the solution computed on it, and what adapting it gave.

    `eta`, `marked`, `parents`, `adapt_status` and `adapt_info` are `None` / `{}` for a cycle
    that was not adapted (the last one). `parents` maps the next cycle's mesh back to this one.
    `adapt_status` is `None` in a dry run (its outputs are placeholders).
    """

    cycle: int
    mesh: Artifact
    solution: Artifact
    adapt_status: str | None = None
    eta: Artifact | None = None
    marked: Artifact | None = None
    parents: Artifact | None = None
    solve_info: dict[str, Any] = field(default_factory=dict)
    adapt_info: dict[str, Any] = field(default_factory=dict)


def _solve_outputs(result: Any, *, dry_run: bool = False) -> tuple[Artifact, dict[str, Any]]:
    """The nodal solution of a `solve(run, mesh)` result and the info of the solve itself."""
    if isinstance(result, Artifact):
        return result, {} if dry_run else dict(result.info or {})
    if isinstance(result, Mapping):
        solution = result.get("solution", result.get("field"))
        if not isinstance(solution, Artifact):
            raise TypeError("solve(run, mesh) must return an Artifact or a dict with a 'solution' or 'field' Artifact")
        if dry_run:
            return solution, {}
        solver = result.get("solver_result")
        info = solver.info if isinstance(solver, Artifact) else solution.info
        return solution, dict(info or {})
    raise TypeError(f"solve(run, mesh) returned {type(result).__name__}; expected an Artifact or a dict")


ADAPT_STATUSES = frozenset({"adapted", "converged", "limit_reached", "unchanged"})
"""The statuses `poisson_adapt` reports (`AdaptationStatus`); `amr_loop` rejects anything else."""


def amr_loop(
    run: RunContext,
    mesh: Artifact | str | os.PathLike[str],
    solve: Callable[[RunContext, Any], Any],
    *,
    adapt_config: Mapping[str, Any],
    max_cycles: int,
    initial_state: Artifact | str | os.PathLike[str] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Solve, then adapt, for at most `max_cycles` solves (PoissonDriver's cycle order).

    `solve(run, mesh)` returns the nodal solution: an `Artifact`, or a dict with a `"solution"`
    or `"field"` Artifact (so `poisson_test_solver.stages.solve_mesh` plugs in as is) and
    optionally `"solver_result"` (its info becomes `solve_info`). `options` go to every
    `adapt_mesh` call. Safe for dry runs and SLURM sharding: call `compare(...)` before the
    loop; the loop only stops early on a non-`adapted` status when `not run.dry_run`.

    Returns `{"mesh", "solution", "cycles", "status", "state"}`: the last mesh and the solution
    on it, one `AmrCycle` per solve, the stop status (the last adapt status, `"max_cycles"` if
    every cycle adapted, `"dry_run"` in a dry run) and the last adapter state. Outside a dry
    run, an adapt status that is missing or not one of `ADAPT_STATUSES` raises `RuntimeError`.
    """
    if isinstance(max_cycles, bool) or not isinstance(max_cycles, int) or max_cycles < 1:
        raise ValueError(f"max_cycles must be a positive int, got {max_cycles!r}")
    cycles: list[AmrCycle] = []
    state = initial_state
    status = "dry_run" if run.dry_run else "max_cycles"
    solution: Artifact | None = None
    for cycle in range(max_cycles):
        solution, solve_info = _solve_outputs(solve(run, mesh), dry_run=run.dry_run)
        mesh_art = mesh if isinstance(mesh, Artifact) else run.raw_file(mesh, name="mesh")
        if cycle + 1 == max_cycles:
            cycles.append(AmrCycle(cycle=cycle, mesh=mesh_art, solution=solution, solve_info=solve_info))
            break
        adapted = adapt_mesh(run, mesh_art, solution, config=adapt_config, state=state, **options)
        adapt_info = {} if run.dry_run else dict(adapted["mesh"].info or {})
        cycle_status = None if run.dry_run else adapt_info.get("status")
        if not run.dry_run and cycle_status not in ADAPT_STATUSES:
            raise RuntimeError(f"amr_loop: cycle {cycle}: adapt_mesh reported status {cycle_status!r}; "
                               f"expected one of {sorted(ADAPT_STATUSES)}")
        cycles.append(
            AmrCycle(
                cycle=cycle,
                mesh=mesh_art,
                solution=solution,
                adapt_status=cycle_status,
                eta=adapted["eta"],
                marked=adapted["marked"],
                parents=adapted["parents"],
                solve_info=solve_info,
                adapt_info=adapt_info,
            )
        )
        mesh, state = adapted["mesh"], adapted["state"]
        if not run.dry_run and cycle_status != "adapted":
            status = cycle_status
            break
    assert solution is not None
    return {"mesh": cycles[-1].mesh, "solution": solution, "cycles": cycles, "status": status, "state": state}
