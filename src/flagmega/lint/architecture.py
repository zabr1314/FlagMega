# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Purity and plugin checks that go beyond import direction."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

from flagmega.lint.layers import classify_module, matches_module
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, cached_findings

CORE_PURITY = "arch/core-purity"
PLUGIN_ISOLATION = "arch/plugin-isolation"
RUNTIME_ISOLATION = "arch/runtime-isolation"

_CORE_DIALECTS = {"builtin", "control", "shapes", "tensors", "math", "nn", "distributed", "tir"}
_HARDWARE = re.compile(
    r"(?<![a-z0-9])(?:sm89|sm90|sm120|gfx942|gfx1100|gfx1201|c220|ascend|iluvatar|corex)(?![a-z0-9])",
    re.I,
)
_STRING_COMPOSITION = re.compile(r"""\\[0-7xuUN]|["']\s*[rRuU]?["']""")
_OTHER_HAL = re.compile(r"(?<![a-z0-9])(?:ascend|amd|gfx[0-9]*)(?![a-z0-9])", re.I)
_BRANCHES = (ast.If, ast.IfExp, ast.While, ast.Assert, ast.comprehension, ast.match_case)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def name_of(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _branch_terms(node: ast.AST) -> Iterator[ast.AST]:
    if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
        yield from ast.walk(node.test)
    elif isinstance(node, ast.comprehension):
        for test in node.ifs:
            yield from ast.walk(test)
    elif isinstance(node, ast.match_case):
        yield from ast.walk(node.pattern)
        if node.guard is not None:
            yield from ast.walk(node.guard)


def _backend_branch(node: ast.AST) -> Iterator[tuple[int, str]]:
    for part in _branch_terms(node):
        if (isinstance(part, ast.Constant) and isinstance(part.value, str)
                and (_HARDWARE.search(part.value) or part.value.lower() in {"triton", "cpp"})):
            yield part.lineno, part.value


def _concrete_method(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = method.body
    if ast.get_docstring(method) is not None:
        body = body[1:]
    if len(body) != 1:
        return True
    statement = body[0]
    return not (
        isinstance(statement, ast.Pass)
        or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            and statement.value.value is Ellipsis)
        or (isinstance(statement, ast.Raise)
            and (name_of(statement.exc) == "NotImplementedError"
                 or isinstance(statement.exc, ast.Call) and name_of(statement.exc.func) == "NotImplementedError"))
    )


def check_purity(sources: Mapping[str, PythonSource], source_root: Path) -> Iterator[Finding]:
    ops_root = source_root / "ir/ops"
    if ops_root.is_dir():
        for directory in sorted(ops_root.iterdir()):
            if directory.is_dir() and directory.name not in _CORE_DIALECTS and any(directory.rglob("*.py")):
                path = (SOURCE_DIRECTORY / directory.relative_to(source_root)).as_posix()
                yield Finding(CORE_PURITY, path, 1, "Custom operator dialects belong under dialects/")
    scoped = (source for source in sources.values()
              if source.path.parts[0] in {"ir", "pattern_match", "contracts", "passes", "stages.py"})
    yield from cached_findings(source_root.parents[1], "core-purity", scoped, _check_pure_source, Path(__file__))


def _check_pure_source(source: PythonSource) -> Iterator[Finding]:
    in_ops = source.path.parts[:2] == ("ir", "ops")
    if in_ops:
        for edge in source.imports:
            if matches_module(edge.name, "torch"):
                yield source.finding(CORE_PURITY, edge.line, "PyTorch belongs in an evaluator provider")
    folded = source.text.lower()
    check_branches = (
        _HARDWARE.search(folded) or "triton" in folded or "cpp" in folded or _STRING_COMPOSITION.search(source.text)
    )
    check_evaluate = in_ops and "evaluate" in source.text
    check_literals = (
        source.path.parts[0] in {"ir", "contracts", "pattern_match"}
    )
    if not (check_literals or check_branches or check_evaluate):
        return
    dispatch_method = None
    if source.path == Path("ir/ops/core.py"):
        dispatch_method = next(
            (method for cls in source.tree.body if isinstance(cls, ast.ClassDef) and cls.name == "OpDefinition"
             for method in cls.body if isinstance(method, ast.FunctionDef) and method.name == "evaluate"),
            None,
        )
    for node in ast.walk(source.tree):
        if check_literals:
            value = _core_declaration(node)
            if value is not None and _HARDWARE.search(value):
                yield source.finding(CORE_PURITY, node.lineno, f"Hardware-specific core declaration {value!r}")
        if check_branches and isinstance(node, _BRANCHES):
            for line, value in _backend_branch(node):
                yield source.finding(CORE_PURITY, line, f"Hardware or backend branch on {value!r}")
        if (check_evaluate and isinstance(node, _FUNCTIONS) and node.name == "evaluate"
                and (node is not dispatch_method or not _evaluation_dispatch(node)) and _concrete_method(node)):
            yield source.finding(CORE_PURITY, node.lineno, "Concrete evaluate belongs in an evaluator provider")


def _core_declaration(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, (ast.ClassDef, *_FUNCTIONS)):
        return node.name
    if isinstance(node, ast.arg):
        return node.arg
    if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Store):
        return name_of(node)
    return None


def _evaluation_dispatch(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    calls = [name_of(node.func) for node in ast.walk(method) if isinstance(node, ast.Call)]
    return sorted(calls, key=str) == [
        "EvaluationError", "evaluate_op", "get_evaluate_dispatcher", "supports_op",
    ]


def check_plugins(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    for source in sources.values():
        root = source.path.parts[0]
        for edge in source.imports:
            target = edge.name
            forbidden = (
                root == "codegen" and source.path.parts[1] not in {"triton", "cpp"}
                and any(matches_module(target, prefix)
                        for prefix in ("flagmega.codegen.triton", "flagmega.codegen.cpp"))
                or root == "targets" and matches_module(target, "flagmega.codegen")
                or root == "codegen" and matches_module(target, "flagmega.targets")
                or root == "artifacts" and any(matches_module(target, prefix) for prefix in (
                    "flagmega.codegen.triton", "flagmega.codegen.cpp", "flagmega.importer",
                ))
            )
            if forbidden:
                yield source.finding(PLUGIN_ISOLATION, edge.line, f"Plugin cross-import {target}")
        if source.module == "flagmega.contracts.target":
            for node in source.tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "Target":
                    for member in node.body:
                        if _declares_member(member, "triton_implementation_model"):
                            yield source.finding(PLUGIN_ISOLATION, member.lineno, "Target must be backend-neutral")
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Call) and _legacy_target_call(source.module, node):
                yield source.finding(PLUGIN_ISOLATION, node.lineno, "Use the target build context")


def _declares_member(node: ast.stmt, name: str) -> bool:
    if isinstance(node, _FUNCTIONS):
        return node.name == name
    if isinstance(node, ast.AnnAssign):
        return name_of(node.target) == name
    return isinstance(node, ast.Assign) and any(name_of(target) == name for target in node.targets)


def _legacy_target_call(module: str, node: ast.Call) -> bool:
    if isinstance(node.func, ast.Attribute) and node.func.attr == "for_module":
        return True
    return module == "flagmega.compiler" and (
        name_of(node.func) in {"copy", "deepcopy"}
        and any(
            name_of(value) == "get_target" or isinstance(value, ast.Call) and name_of(value.func) == "get_target"
            for value in (*node.args, *(kw.value for kw in node.keywords))
        )
    )


def check_runtime(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    modules = set(sources)
    for source in sources.values():
        if source.path.parts[0] != "runtime":
            continue
        for edge in source.imports:
            target = edge.resolve(modules)
            if not matches_module(target, "flagmega"):
                continue
            try:
                layer, domain = classify_module(target)
            except AssertionError:
                continue  # The layer rule reports unclassified imports.
            if layer in {"L3", "L6"} or domain in {
                "codegen", "codegen.cpp", "codegen.triton", "targets", "importer", "rules", "egraph", "evaluator",
            }:
                yield source.finding(RUNTIME_ISOLATION, edge.line, f"Runtime imports compiler module {target}")
        yield from _runtime_structure(source)


def _runtime_structure(source: PythonSource) -> Iterator[Finding]:
    backend = {
        Path("runtime/backends/triton/runtime.py"): "TritonCallGraphRuntime",
        Path("runtime/backends/cpp/runtime.py"): "CppCallGraphRuntime",
    }
    if name := backend.get(source.path):
        bases = [tuple(name_of(base) for base in node.bases) for node in source.tree.body
                 if isinstance(node, ast.ClassDef) and node.name == name]
        if bases != [("BaseCallGraphRuntime",)]:
            yield source.finding(RUNTIME_ISOLATION, 1, f"{name} must directly subclass BaseCallGraphRuntime")
    if source.path.parts[:3] == ("runtime", "hal", "nvidia"):
        for edge in source.imports:
            if _OTHER_HAL.search(edge.name):
                yield source.finding(RUNTIME_ISOLATION, edge.line, f"Non-NVIDIA import in NVIDIA HAL: {edge.name}")
        for node in ast.walk(source.tree):
            value = node.value if isinstance(node, ast.Constant) else name_of(node)
            if isinstance(value, str) and _OTHER_HAL.search(value):
                yield source.finding(RUNTIME_ISOLATION, node.lineno, f"Non-NVIDIA logic in NVIDIA HAL: {value!r}")
    if source.path == Path("runtime/core/loader.py"):
        from flagmega.lint.safety import environment_mutations

        for line in environment_mutations(source.tree):
            yield source.finding(RUNTIME_ISOLATION, line, "The loader must leave process environment to the HAL")
