# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Source taxonomy and operator layout checks."""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise
from pathlib import Path

from flagmega.codegen.categories import KERNEL_FAMILY_CATEGORIES, OP_CATEGORY_SET
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource
from flagmega.lint.static import _template_root

_RULE = "arch/module-hygiene"
_TRITON = "codegen/triton"
_TRITON_FILES = {
    "__init__.py", "backend.py", "cost_model.py", "implementation.py", "kernel_call_renderers.py",
    "lowering.py", "module.py.jinja", "programs.py.jinja", "registry.py", "renderer.py",
    "selection.py", "templates.py", "tir_package.py",
}
_TRITON_PACKAGES = {
    "assets", "candidates", "catalogs", "descriptors", "entrypoints", "families", "formats",
    "kernels", "layout", "microkernels", "programs", "renderers",
}
_RENDERERS = "flagmega.codegen.triton.renderers"
_LEVELS = {
    category: level
    for level, categories in enumerate((
        ("common",),
        ("distributed",),
        ("tensor", "elementwise"),
        ("quantized", "norm"),
        ("matmul", "attention", "recurrent", "moe", "residual", "embedding", "sampling"),
    ))
    for category in categories
}
_CATEGORY_ROOTS = {
    f"{_TRITON}/renderers": {"__init__.py", "common.py"},
    f"{_TRITON}/candidates": {"__init__.py", "core.py", "workspaces.py"},
    f"{_TRITON}/catalogs": {"__init__.py", "core.py", "portable.py", "specification.py"},
    f"{_TRITON}/microkernels": {"__init__.py", "core.py", "materialization.py", "selection.py"},
    "ir/ops/nn": {"__init__.py"},
    "passes/graph": {"__init__.py"},
}
_OLD_ROOTS = (f"{_TRITON}/abi", "codegen/cpp/kernels", "ir/ops/ftt", "rules/ftt", "targets/nvidia/ops")


def _finding(root: Path, path: Path, message: str) -> Finding:
    return Finding(_RULE, (SOURCE_DIRECTORY / path.relative_to(root)).as_posix(), 1, message)


def _live_dirs(path: Path) -> set[Path]:
    if not path.is_dir():
        return set()
    return {item for item in path.iterdir() if item.is_dir() and any(
        file.is_file() and file.suffix not in {".pyc", ".pyo"} for file in item.rglob("*")
    )}


def _catalog_layout(root: Path) -> Iterator[Finding]:
    for name, allowed in _CATEGORY_ROOTS.items():
        base = root / name
        allowed_dirs = OP_CATEGORY_SET | {"platforms"} if name.startswith(f"{_TRITON}/") else OP_CATEGORY_SET
        for directory in sorted(_live_dirs(base)):
            if directory.name not in allowed_dirs:
                yield _finding(root, directory, "Expected an operator category directory")
        for path in sorted(base.glob("*.py")):
            if path.name not in allowed:
                yield _finding(root, path, "Place operator modules under their category")
    for name in _OLD_ROOTS:
        for path in sorted((root / name).rglob("*")):
            if path.is_file() and path.suffix not in {".pyc", ".pyo"}:
                yield _finding(root, path, "Obsolete operator directory")
    base = root / _TRITON
    for directory in sorted(_live_dirs(base)):
        if directory.name not in _TRITON_PACKAGES:
            yield _finding(root, directory, "Unexpected Triton package directory")
    if base.is_dir():
        for file in sorted(base.iterdir()):
            if file.is_file() and file.name not in _TRITON_FILES:
                yield _finding(root, file, "Put new Triton implementation modules in a backend package")


def _kernel_layout(root: Path) -> Iterator[Finding]:
    for name in (f"{_TRITON}/kernels", "codegen/cpp/templates/kernels"):
        base = root / name
        if not base.is_dir():
            continue
        for file in sorted(base.iterdir()):
            if file.is_file() and file.name != "__init__.py":
                yield _finding(root, file, "Place kernel templates under their operator category")
        for directory in sorted(_live_dirs(base)):
            category = directory.name
            if category == "_shared":
                continue
            if category not in OP_CATEGORY_SET:
                yield _finding(root, directory, "Expected an operator category directory")
            for family in sorted(_live_dirs(directory)):
                if KERNEL_FAMILY_CATEGORIES.get(family.name) != category:
                    yield _finding(root, family, f"Kernel family {family.name!r} is outside its registered category")
            for file in sorted(directory.iterdir()):
                if file.is_file() and file.name != "__init__.py":
                    yield _finding(root, file, "Place kernel templates under their family")


def _renderer_edges(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    renderers = {name: source for name, source in sources.items()
                 if name == _RENDERERS or name.startswith(_RENDERERS + ".")}
    modules = set(sources)
    graph: TopologicalSorter[str] = TopologicalSorter()
    for name, source in renderers.items():
        caller = name.removeprefix(_RENDERERS + ".").split(".")[0]
        for edge in source.imports:
            target = edge.resolve(modules)
            if target == "flagmega.codegen.triton.kernel_call_renderers":
                yield source.finding(_RULE, edge.line, "Renderer must not depend on its facade")
            if not target.startswith(_RENDERERS + "."):
                continue
            callee = target.removeprefix(_RENDERERS + ".").split(".")[0]
            if name == _RENDERERS or not (
                caller == callee != "common" or _LEVELS.get(callee, 99) < _LEVELS.get(caller, -1)
            ):
                yield source.finding(_RULE, edge.line, f"Renderer category edge {caller} -> {callee} is forbidden")
            if target not in renderers:
                yield source.finding(_RULE, edge.line, f"Renderer dependency {target} does not exist")
            graph.add(name, target)
    try:
        graph.prepare()
    except CycleError as error:
        cycle = error.args[1]
        yield renderers[cycle[0]].finding(_RULE, 1, "Renderer import cycle: " + " -> ".join(cycle))


def check_taxonomy(sources: Mapping[str, PythonSource], source_root: Path) -> Iterator[Finding]:
    yield from _catalog_layout(source_root)
    yield from _kernel_layout(source_root)
    yield from _renderer_edges(sources)
    for source in sources.values():
        if source.path.as_posix().startswith(f"{_TRITON}/catalogs/") and len(source.text.splitlines()) >= 400:
            yield source.finding(_RULE, 400, "Catalog modules must have fewer than 400 lines")


PLATFORM_VOCAB = "taxonomy/platform-vocab"
PLATFORM_PLACEMENT = "taxonomy/platform-placement"
NO_REDUNDANT_AFFIX = "taxonomy/no-redundant-affix"
DTYPE_VOCAB = "taxonomy/dtype-vocab"
MAX_FLAT_FILES = "taxonomy/max-flat-files"
FILE_EXTENSION_AND_PARTIALS = "taxonomy/file-extension-and-partials"
TRANSFORM_VERB_PREFIX = "taxonomy/transform-verb-prefix"

_ALLOWED_VENDORS: Mapping[str, frozenset[str]] = {
    "nvidia": frozenset({"sm89", "sm90", "sm120", "common"}),
    "amd": frozenset({"gfx942", "gfx1100", "gfx1151", "gfx1201", "common"}),
    "ascend": frozenset({"c220", "common"}),
    "enflame": frozenset({"gcu400", "common"}),
    "iluvatar": frozenset({"bi_v150", "common"}),
    "espressif": frozenset({"esp32p4", "common"}),
    "hexagon": frozenset({"v73", "v81", "common"}),
    "spacemit": frozenset({"k3", "common"}),
    "riscv64": frozenset({"rvv"}),
    "cpu": frozenset({"aarch64", "common"}),
    "cpu_worker": frozenset({"aarch64", "common"}),
}
_DEPRECATED_PLATFORM_TOKENS = frozenset({"corex", "ascend_910"})
_PLATFORM_TOKENS = frozenset({
    "nvidia", "amd", "ascend", "enflame", "iluvatar", "corex", "espressif", "esp32p4", "spacemit", "k3",
    "sm89", "sm90", "sm120", "gfx942", "gfx1100", "gfx1151", "gfx1201", "c220", "gcu400", "bi_v150",
})
_VENDOR_DIRS = frozenset(_ALLOWED_VENDORS)
_ARCHITECTURES = frozenset().union(*_ALLOWED_VENDORS.values())
_PLATFORM_CONTAINERS = {
    ("targets",): frozenset({"core", "ftt"}),
    ("runtime", "hal"): frozenset(),
    ("runtime", "backends", "triton", "kernels"): frozenset({"portable"}),
    ("dialects", "hardware"): frozenset(),
    ("codegen", "cpp", "ftt", "include", "ftt", "arch"): frozenset(),
}
_PLACEMENT_EXEMPTIONS = tuple(Path(path) for path in (
    "optimize/assets", "codegen/cpp/ftt", "codegen/triton/kernels/matmul/sm90_pdl_gemv",
))
_ROLE_SUFFIXES = {
    "renderers": ("_renderer", "_renderers", "_implementations"),
    "providers": ("_provider", "_providers"),
    "catalogs": ("_implementations", "_model", "_models"),
}
_PASS_BASES = frozenset({
    Path("passes/core/function_pass.py"), Path("passes/core/prim_function_pass.py"),
})
_RUNTIME_KERNELS = Path("runtime/backends/triton/kernels")
_FROZEN_IQ4_Q8_KERNEL_FAMILIES = frozenset({"iq4_q8_glu", "iq4_q8_interleaved", "iq4_q8_projection"})
QUANTIZATION_FORMATS = frozenset({
    "block_fp8", "iq4_xs", "iq4_xs_q8_1", "nvfp4", "q4_0", "q4_0x8", "q5_k", "q6_k", "q6_k_q8_1", "q8_0", "q8_1",
})
_QUANTIZED_KERNELS = ("codegen", "triton", "kernels", "quantized")
_NATIVE_ROOTS = tuple(Path(path) for path in (
    "codegen/triton/assets", "codegen/cpp/ftt", "optimize/assets",
    "runtime/device/hexagon_host", "runtime/native",
))
_NATIVE_SUFFIXES = frozenset({".cu", ".cuh", ".cpp", ".h", ".hpp"})
_PRIVATE_MODULES = frozenset({"__init__.py", "__main__.py", "_version.py"})
_TEMPLATE_TAG = re.compile(
    r"\{#.*?#\}|\{%[-+]?\s*raw\s*[-+]?%\}.*?\{%[-+]?\s*endraw\s*[-+]?%\}"
    r"|\{%[-+]?\s*(include|import|from|set)\s+(.*?)%\}",
    re.DOTALL,
)
_TEMPLATE_LITERAL = re.compile(r"""(['"])([^'"]+\.jinja)\1""")
_TEMPLATE_BINDING = re.compile(r"""^([a-zA-Z_]\w*)\s*=\s*(['"])([^'"]+\.jinja)\2\s*[-+]?\s*$""")
_TEMPLATE_NAME = re.compile(r"^[a-zA-Z_]\w*")
_TRANSFORM_VERBS = frozenset({
    "absorb", "bind", "canonicalize", "combine", "commute", "decompose",
    "eliminate", "fold", "form", "fuse", "hoist", "insert", "lift", "lower",
    "materialize", "outline", "pack", "plan", "prepare", "promote", "propagate",
    "rewrite", "route", "sink", "specialize", "split", "thread",
})


def taxonomy_paths(root: Path) -> tuple[Path, ...]:
    """Collect source-relative paths once for the selected path rules."""
    files = []
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(name for name in subdirs if name != "__pycache__")
        relative = Path(directory).relative_to(root)
        files.extend(relative / name for name in sorted(names) if not name.endswith((".pyc", ".pyo")))
    return tuple(files)


def _path_finding(rule: str, path: Path, message: str) -> Finding:
    return Finding(rule, (SOURCE_DIRECTORY / path).as_posix(), 1, message)


def _stem(path: Path) -> str:
    if path.name.endswith((".py.jinja", ".cpp.jinja")):
        return Path(path.stem).stem
    return path.stem


def _tokens(name: str) -> set[str]:
    pieces = name.split("_")
    return set(pieces) | {f"{left}_{right}" for left, right in pairwise(pieces)}


def _platform_containers(parts: tuple[str, ...]) -> Iterator[tuple[int, frozenset[str]]]:
    for prefix, exemptions in _PLATFORM_CONTAINERS.items():
        if parts[:len(prefix)] == prefix:
            yield len(prefix), exemptions
    for index, name in enumerate(parts):
        if name == "platforms":
            yield index + 1, frozenset()


def _platform_directory_findings(parts: tuple[str, ...]) -> Iterator[Finding]:
    for start, exemptions in _platform_containers(parts):
        if start >= len(parts):
            continue
        vendor = parts[start]
        if vendor in exemptions:
            continue
        if vendor not in _ALLOWED_VENDORS:
            yield _path_finding(PLATFORM_VOCAB, Path(*parts[:start + 1]), f"Unknown platform vendor {vendor!r}")
        elif start + 1 < len(parts):
            arch = parts[start + 1]
            if arch != "passes" and arch not in _ALLOWED_VENDORS[vendor]:
                yield _path_finding(
                    PLATFORM_VOCAB, Path(*parts[:start + 2]), f"Unknown architecture {arch!r} for {vendor!r}",
                )


def check_platform_vocab(paths: tuple[Path, ...]) -> Iterator[Finding]:
    directories = set()
    for path in paths:
        parts = path.parts[:-1]
        deprecated = _DEPRECATED_PLATFORM_TOKENS.intersection(
            token for name in (*parts, _stem(path)) for token in _tokens(name)
        )
        if deprecated:
            vocabulary = ", ".join(sorted(deprecated))
            yield _path_finding(PLATFORM_VOCAB, path, f"Deprecated platform vocabulary: {vocabulary}")
        directories.add(parts)
    for parts in sorted(directories):
        yield from _platform_directory_findings(parts)


def check_platform_placement(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if _VENDOR_DIRS.intersection(path.parts[:-1]) or any(path.is_relative_to(p) for p in _PLACEMENT_EXEMPTIONS):
            continue
        if tokens := _PLATFORM_TOKENS.intersection(_tokens(_stem(path))):
            yield _path_finding(PLATFORM_PLACEMENT, path, "Place platform files under their vendor: " + ", ".join(
                sorted(tokens),
            ))


def _platform_affix(parts: tuple[str, ...], stem: str) -> bool:
    if len(parts) < 2:
        return False
    vendor, arch = parts[-2:]
    if vendor not in _VENDOR_DIRS or arch not in _ARCHITECTURES:
        return False
    return (
        stem.startswith((f"{vendor}_", f"{arch}_"))
        or stem.endswith((f"_{vendor}", f"_{arch}"))
        or f"_{arch}_" in stem
    )


def _has_redundant_affix(path: Path, stem: str) -> bool:
    parts = path.parts[:-1]
    return (
        any(role in parts and stem.endswith(suffixes) for role, suffixes in _ROLE_SUFFIXES.items())
        or ("providers" in parts and stem.startswith("_providers_"))
        or ("passes" in parts and path not in _PASS_BASES and stem.endswith("_pass"))
        or (path.is_relative_to(_RUNTIME_KERNELS) and stem.endswith(("_kernel", "_kernels")))
        or _platform_affix(parts, stem.lstrip("_"))
    )


def check_no_redundant_affix(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if path.suffix in {".py", ".jinja"} and path.name != "__init__.py" and _has_redundant_affix(path, _stem(path)):
            yield _path_finding(NO_REDUNDANT_AFFIX, path, f"File name has a redundant affix: {path.name}")


def check_dtype_vocab(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        parts = path.parts
        quantized = len(parts) > 5 and parts[:4] == _QUANTIZED_KERNELS
        family = parts[4] if quantized else ""
        directories = parts[:-1]
        frozen = family in _FROZEN_IQ4_Q8_KERNEL_FAMILIES
        if frozen:
            directories = parts[5:-1]
        if any("iq4_q8" in name for name in directories) or (
            "iq4_q8" in path.name and not (frozen and path.suffix == ".jinja")
        ):
            yield _path_finding(DTYPE_VOCAB, path, "Use iq4_xs_q8_1 in place of iq4_q8")
        if path.suffix != ".jinja":
            continue
        forbidden = ()
        if family in {"block_fp8", "gated_block_fp8"}:
            forbidden = ("iq4", "q4_0", "q5_k", "q6_k", "nvfp4", "gguf")
        elif family.startswith("nvfp4_"):
            forbidden = ("fp8", "iq4", "q4_0", "q5_k", "q6_k")
        if any(token in path.name for token in forbidden):
            yield _path_finding(DTYPE_VOCAB, path, f"Template mixes formats in kernel family {family!r}")


def _op_enumeration(parts: tuple[str, ...]) -> bool:
    return (
        parts[:2] == ("ir", "ops")
        or (parts[:1] == ("dialects",) and parts[-1] == "ops")
        or parts == ("dialects", "ftt", "rules", "vectorize", "propagation")
    )


def check_max_flat_files(paths: tuple[Path, ...]) -> Iterator[Finding]:
    counts = Counter(path.parent for path in paths if path.suffix == ".py" and path.name != "__init__.py")
    for parent, count in counts.items():
        if count > 20 and not _op_enumeration(parent.parts):
            yield _path_finding(MAX_FLAT_FILES, parent, f"Directory contains {count} direct Python modules (limit 20)")


def _check_extensions(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if path.suffix in _NATIVE_SUFFIXES and not any(path.is_relative_to(root) for root in _NATIVE_ROOTS):
            message = f"Extension {path.suffix} requires a native asset root"
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, message)
        elif path.suffix == ".md" and path.name != "README.md":
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, "Package Markdown files must be named README.md")
        elif path.suffix == ".py" and path.name.startswith("_") and path.name not in _PRIVATE_MODULES:
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, "Python module has a leading underscore")


def _source_template_root(path: Path) -> Path:
    codegen = Path("codegen")
    return _template_root(path, codegen) if path.is_relative_to(codegen) else Path()


def _referenced_templates(root: Path, templates: tuple[Path, ...]) -> set[tuple[Path, Path]]:
    referenced = set()
    bindings = defaultdict(set)
    indirect = set()
    for path in templates:
        template_root = _source_template_root(path)
        text = (root / path).read_text(encoding="utf-8")
        for kind, expression in _TEMPLATE_TAG.findall(text):
            if not kind:
                continue
            if kind == "set":
                if binding := _TEMPLATE_BINDING.fullmatch(expression):
                    bindings[template_root, binding[1]].add(binding[3])
                continue
            for _, name in _TEMPLATE_LITERAL.findall(expression):
                fragment = Path(os.path.normpath(template_root / name))
                if fragment != path:
                    referenced.add((template_root, fragment))
            if variable := _TEMPLATE_NAME.match(expression):
                indirect.add((template_root, variable[0], path))
    for template_root, variable, path in indirect:
        for name in bindings.get((template_root, variable), ()):
            fragment = Path(os.path.normpath(template_root / name))
            if fragment != path:
                referenced.add((template_root, fragment))
    return referenced


def check_file_extension_and_partials(root: Path, paths: tuple[Path, ...]) -> Iterator[Finding]:
    yield from _check_extensions(paths)
    templates = tuple(path for path in paths if path.suffix == ".jinja")
    referenced = _referenced_templates(root, templates)
    variants = set(templates)
    for path in templates:
        if not path.name.startswith("_") or not path.name.endswith((".py.jinja", ".cpp.jinja")):
            continue
        if (_source_template_root(path), path) not in referenced:
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, "Template partial is unreferenced")
        if path.with_name(path.name.lstrip("_")) in variants:
            message = "Template partial conflicts with a renderable variant"
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, message)


def _is_transform(parts: tuple[str, ...]) -> bool:
    return (
        (len(parts) == 3 and parts[:2] == ("passes", "functions"))
        or (len(parts) == 4 and (
            parts[:3] == ("dialects", "ftt", "rules")
            or parts[:2] == ("passes", "graph")
            or (parts[:2] == ("rules", "neutral") and parts[2] in {"algebraic", "fusion"})
            or (parts[:2] == ("passes", "tir") and parts[2] in {"fusion", "lowering"})
        ))
        or (len(parts) == 5 and parts[0] == "targets" and parts[1] in _VENDOR_DIRS
            and parts[2] in _ALLOWED_VENDORS[parts[1]] and parts[3] == "passes")
    )


def check_transform_verb_prefix(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if path.suffix != ".py" or path.name == "__init__.py" or not _is_transform(path.parts):
            continue
        if path.stem.endswith(("_analysis", "_cost", "_verifier")) or path.stem.split("_", 1)[0] in _TRANSFORM_VERBS:
            continue
        yield _path_finding(TRANSFORM_VERB_PREFIX, path, "Transform module name must start with an imperative verb")
