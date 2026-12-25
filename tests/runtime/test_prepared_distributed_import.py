# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for optional FlagTree distributed runtime imports in PreparedKernel."""

from __future__ import annotations

import gc
import sys
from contextvars import ContextVar
from types import ModuleType, SimpleNamespace

import pytest

import flagmega.runtime.core.prepared as prepared_runtime
from flagmega.runtime import PreparedKernel, ResourceContract


class _Metadata:
    num_warps = 1
    shared = 0
    ptxas_stack_frame_bytes = 0
    ptxas_spill_store_bytes = 0
    ptxas_spill_load_bytes = 0


class _Compiled:
    metadata = _Metadata()
    n_regs = 8
    n_spills = 0
    function = object()
    packed_metadata = object()
    name = "optional-distributed-test"

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def launch_metadata(self, grid, stream, *arguments):
        return ("meta", grid, stream, len(arguments))

    @property
    def run(self):
        return lambda *args: self.calls.append(args)


_ABSENT = object()


def _install_fake_triton(monkeypatch, *, distributed=_ABSENT, include_allocation: bool = False):
    enter_hook = object()
    exit_hook = object()
    triton_mod = ModuleType("triton")
    triton_mod.__path__ = []
    triton_mod.knobs = SimpleNamespace(
        runtime=SimpleNamespace(launch_enter_hook=enter_hook, launch_exit_hook=exit_hook),
    )
    runtime_mod = ModuleType("triton.runtime")
    runtime_mod.__path__ = []
    triton_mod.runtime = runtime_mod

    monkeypatch.setattr(prepared_runtime, "_MISSING_DISTRIBUTED_STATE", None)
    monkeypatch.setitem(sys.modules, "triton", triton_mod)
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime_mod)
    if distributed is _ABSENT:
        monkeypatch.delitem(sys.modules, "triton.runtime._distributed", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "triton.runtime._distributed", distributed)

    allocator = None
    if include_allocation:
        allocation_mod = ModuleType("triton.runtime._allocation")
        allocator = ContextVar("_test_triton_allocator", default=None)
        allocation_mod._allocator = allocator
        runtime_mod._allocation = allocation_mod
        monkeypatch.setitem(sys.modules, "triton.runtime._allocation", allocation_mod)
    else:
        monkeypatch.delitem(sys.modules, "triton.runtime._allocation", raising=False)

    return enter_hook, exit_hook, allocator


def test_prepared_launch_succeeds_without_triton_distributed_module(monkeypatch):
    enter_hook, exit_hook, _ = _install_fake_triton(monkeypatch, distributed=_ABSENT, include_allocation=False)
    compiled = _Compiled()
    prepared = PreparedKernel(compiled, ("arg0", "arg1"), (0,), grid=(4,), contract=ResourceContract(1, 1))

    prepared.launch("dyn0", stream=101)

    assert len(compiled.calls) == 1
    assert compiled.calls[0] == (
        4, 1, 1,
        101,
        compiled.function,
        compiled.packed_metadata,
        ("meta", (4, 1, 1), 101, 2),
        enter_hook,
        exit_hook,
        "dyn0",
        "arg1",
    )


def test_prepared_launch_caches_missing_distributed_probe_across_launches(monkeypatch):
    _install_fake_triton(monkeypatch, distributed=_ABSENT, include_allocation=False)
    probes: list[str] = []

    class _CountingFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "triton.runtime._distributed":
                probes.append(fullname)
            return None

    monkeypatch.setattr(sys, "meta_path", [_CountingFinder(), *sys.meta_path])
    compiled = _Compiled()
    prepared = PreparedKernel(compiled, ("arg0",), (), grid=(1,), contract=ResourceContract(1, 1))

    for _ in range(5):
        prepared.launch(stream=101)

    assert len(compiled.calls) == 5
    assert len(probes) == 1

    # Registering triton.runtime._distributed afterwards must bypass the negative cache immediately.
    distributed_mod = ModuleType("triton.runtime._distributed")
    distributed_mod.DistributedRtContext = lambda: SimpleNamespace(
        is_lite_mode=True, comm_ptr=0xAA, mem_ptr=0xBB,
    )
    monkeypatch.setitem(sys.modules, "triton.runtime._distributed", distributed_mod)
    prepared.launch(stream=101)
    assert compiled.calls[-1][-3:] == (0xAA, 0xBB, "arg0")


def test_prepared_launch_forwards_lite_distributed_handles_when_enabled(monkeypatch):
    distributed_mod = ModuleType("triton.runtime._distributed")
    distributed_mod.DistributedRtContext = lambda: SimpleNamespace(
        is_lite_mode=True, comm_ptr=0x1111, mem_ptr=0x2222,
    )
    enter_hook, exit_hook, _ = _install_fake_triton(monkeypatch, distributed=distributed_mod)
    compiled = _Compiled()
    prepared = PreparedKernel(compiled, ("arg0",), (), grid=(2, 3), contract=ResourceContract(1, 1))

    prepared.launch(stream=202)

    assert len(compiled.calls) == 1
    assert compiled.calls[0] == (
        2, 3, 1,
        202,
        compiled.function,
        compiled.packed_metadata,
        ("meta", (2, 3, 1), 202, 1),
        enter_hook,
        exit_hook,
        0x1111,
        0x2222,
        "arg0",
    )


def test_prepared_launch_omits_distributed_handles_when_lite_mode_disabled(monkeypatch):
    distributed_mod = ModuleType("triton.runtime._distributed")
    distributed_mod.DistributedRtContext = lambda: SimpleNamespace(
        is_lite_mode=False, comm_ptr=0x1111, mem_ptr=0x2222,
    )
    enter_hook, exit_hook, _ = _install_fake_triton(monkeypatch, distributed=distributed_mod)
    compiled = _Compiled()
    prepared = PreparedKernel(compiled, ("arg0",), (), grid=(1,), contract=ResourceContract(1, 1))

    prepared.launch(stream=303)

    assert len(compiled.calls) == 1
    assert compiled.calls[0] == (
        1, 1, 1,
        303,
        compiled.function,
        compiled.packed_metadata,
        ("meta", (1, 1, 1), 303, 1),
        enter_hook,
        exit_hook,
        "arg0",
    )


def test_prepared_launch_propagates_transitive_missing_dependency_in_distributed(monkeypatch):
    _install_fake_triton(monkeypatch, distributed=_ABSENT)

    class _BrokenDistributedLoader:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "triton.runtime._distributed":
                raise ModuleNotFoundError("No module named 'flagcx_missing'", name="flagcx_missing")
            return None

    monkeypatch.setattr(sys, "meta_path", [_BrokenDistributedLoader(), *sys.meta_path])

    compiled = _Compiled()
    prepared = PreparedKernel(compiled, (), (), grid=(1,), contract=ResourceContract(1, 1))

    with pytest.raises(ModuleNotFoundError, match="flagcx_missing"):
        prepared.launch(stream=404)


def test_prepared_launch_scopes_global_scratch_without_distributed_module(monkeypatch):
    _, _, allocator = _install_fake_triton(monkeypatch, distributed=_ABSENT, include_allocation=True)
    seen_allocators: list[object] = []

    class _Scratch:
        nbytes = 64

        def __call__(self, size, alignment, stream):
            return ("scratch", size, alignment, stream)

    scratch = _Scratch()
    monkeypatch.setattr(
        prepared_runtime,
        "_prepare_global_scratch",
        lambda _compiled, _arguments, _grid, *, allocation_device=None: scratch,
    )

    class _RecordingCompiled(_Compiled):
        def __init__(self, *, fail_in_launch: bool = False, fail_in_run_prop: bool = False) -> None:
            super().__init__()
            self._fail_in_launch = fail_in_launch
            self._fail_in_run_prop = fail_in_run_prop

        @property
        def run(self):
            if self._fail_in_run_prop:
                raise RuntimeError("run property failed")

            def _run(*args):
                seen_allocators.append(allocator.get())
                if self._fail_in_launch:
                    raise RuntimeError("launcher failed")
                self.calls.append(args)

            return _run

    compiled = _RecordingCompiled()
    prepared = PreparedKernel(compiled, (), (), grid=(1,), contract=ResourceContract(1, 1))
    assert allocator.get() is None
    prepared.launch(stream=505)
    assert seen_allocators == [scratch]
    assert allocator.get() is None

    # Exception during launch or while resolving compiled.run must not leak the allocator ContextVar.
    failing_launch = PreparedKernel(
        _RecordingCompiled(fail_in_launch=True), (), (), grid=(1,), contract=ResourceContract(1, 1),
    )
    with pytest.raises(RuntimeError, match="launcher failed"):
        failing_launch.launch(stream=505)
    assert allocator.get() is None

    failing_prop = PreparedKernel(
        _RecordingCompiled(fail_in_run_prop=True), (), (), grid=(1,), contract=ResourceContract(1, 1),
    )
    with pytest.raises(RuntimeError, match="run property failed"):
        failing_prop.launch(stream=505)
    assert allocator.get() is None


def test_negative_cache_invalidates_when_meta_path_finder_replaced_after_gc(monkeypatch):
    _install_fake_triton(monkeypatch, distributed=_ABSENT, include_allocation=False)
    base_meta_path = list(sys.meta_path)
    seen_finders: list[str] = []

    class _FinderA:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "triton.runtime._distributed":
                seen_finders.append("A")
            return None

    class _FinderB:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "triton.runtime._distributed":
                seen_finders.append("B")
                raise ModuleNotFoundError("No module named 'replacement_dep'", name="replacement_dep")
            return None

    compiled = _Compiled()
    prepared = PreparedKernel(compiled, (), (), grid=(1,), contract=ResourceContract(1, 1))

    # Prime the negative cache with _FinderA, then drop and GC _FinderA so pymalloc may reuse its address.
    monkeypatch.setattr(sys, "meta_path", [_FinderA(), *base_meta_path])
    prepared.launch(stream=606)
    monkeypatch.setattr(sys, "meta_path", base_meta_path)
    gc.collect()

    monkeypatch.setattr(sys, "meta_path", [_FinderB(), *base_meta_path])
    with pytest.raises(ModuleNotFoundError, match="replacement_dep"):
        prepared.launch(stream=606)
    assert seen_finders == ["A", "B"]


def test_negative_cache_not_poisoned_by_none_runtime_module(monkeypatch):
    _install_fake_triton(monkeypatch, distributed=_ABSENT, include_allocation=False)
    compiled = _Compiled()
    prepared = PreparedKernel(compiled, (), (), grid=(1,), contract=ResourceContract(1, 1))

    # sys.modules["triton.runtime"] = None halts triton.runtime._distributed without caching a None sentinel.
    monkeypatch.setitem(sys.modules, "triton.runtime", None)
    prepared.launch(stream=707)
    assert prepared_runtime._MISSING_DISTRIBUTED_STATE is None

    # Removing triton.runtime must then surface ModuleNotFoundError for triton.runtime itself.
    monkeypatch.delitem(sys.modules, "triton.runtime", raising=False)
    with pytest.raises(ModuleNotFoundError) as exc_info:
        prepared.launch(stream=707)
    assert exc_info.value.name == "triton.runtime"


def test_non_weakrefable_runtime_stub_and_none_path_do_not_raise_type_error(monkeypatch):
    _install_fake_triton(monkeypatch, distributed=_ABSENT, include_allocation=False)
    compiled = _Compiled()
    prepared = PreparedKernel(compiled, (), (), grid=(1,), contract=ResourceContract(1, 1))

    # Non-weakrefable stub in sys.modules["triton.runtime"] must not raise TypeError during capture.
    monkeypatch.setitem(sys.modules, "triton.runtime", SimpleNamespace(__path__=[], __spec__=None))
    prepared.launch(stream=808)
    assert len(compiled.calls) == 1
    assert prepared_runtime._MISSING_DISTRIBUTED_STATE is None

    # ModuleType with explicit __path__ = None must also handle capture and match without TypeError.
    none_path_mod = ModuleType("triton.runtime")
    none_path_mod.__path__ = None
    monkeypatch.setitem(sys.modules, "triton.runtime", none_path_mod)
    prepared.launch(stream=808)
    prepared.launch(stream=808)
    assert len(compiled.calls) == 3

