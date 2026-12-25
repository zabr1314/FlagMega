# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepared direct C-launcher wrapper for FlagTree Triton kernels.

The wrapper compiles once through the local JIT API. Steady-state launches
call the compiled C launcher directly.
"""

from __future__ import annotations

import sys
import weakref
from collections.abc import Sequence
from contextlib import nullcontext
from math import prod

from flagmega.abi.memory.resources import ResourceContract
from flagmega.errors import RuntimeContractError
from flagmega.runtime.core.device_backend import (
    ACCELERATOR_TYPES,
    device_namespace,
    stream_handle,
    stream_pointer,
    synchronize_device,
)


class PreparedKernel:
    """A compiled specialization with immutable static argument bindings.

    Compiler-requested global scratch is allocated once with the specialization
    and scoped to each direct launch.  A prepared specialization is therefore a
    single-stream object when it owns scratch; callers must prepare a separate
    instance for concurrent streams.
    """

    def __init__(
        self,
        compiled_kernel,
        arguments: Sequence[object],
        dynamic_argument_indices: Sequence[int],
        *,
        grid: Sequence[int],
        contract: ResourceContract,
        allocation_device=None,
    ) -> None:
        self.compiled_kernel = compiled_kernel
        self._arguments = tuple(arguments)
        self._dynamic_indices = tuple(int(value) for value in dynamic_argument_indices)
        self._pointer_alignments = _compiled_pointer_alignments(compiled_kernel, self._arguments)
        self.grid = _normalize_grid(grid)
        self.contract = contract
        if contract.uses_gpu_occupancy or contract.requires_grid_wide_sync:
            _validate_tle_launch_contract(
                compiled_kernel.metadata,
                self.grid,
                direct_only=bool(getattr(compiled_kernel, "is_direct_cubin", False)),
            )
        self._global_scratch = _prepare_global_scratch(compiled_kernel, self._arguments, self.grid,
                                                     allocation_device=allocation_device)
        self._scratch_stream = None
        if getattr(compiled_kernel, "is_direct_cubin", False):
            self._launch_admission = None
            self._launcher = None
            self._direct_session = compiled_kernel.bind_session(
                self._arguments, self._dynamic_indices, self._global_scratch,
            )
        else:
            self._direct_session = None
            self._launch_admission = _rdna_launch_admission(compiled_kernel, self.grid, allocation_device)
            self._launcher = _instance_launcher(compiled_kernel, self._launch_admission)
        self._allocation_device = allocation_device
        if len(set(self._dynamic_indices)) != len(self._dynamic_indices):
            raise RuntimeContractError("Prepared dynamic argument indices must be unique.")
        if any(value < 0 or value >= len(self._arguments) for value in self._dynamic_indices):
            raise RuntimeContractError("Prepared dynamic argument index is outside the kernel signature.")

    @property
    def dynamic_argument_count(self) -> int:
        return len(self._dynamic_indices)

    @property
    def static_argument_indices(self) -> tuple[int, ...]:
        dynamic = set(self._dynamic_indices)
        return tuple(index for index in range(len(self._arguments)) if index not in dynamic)

    @property
    def resource_report(self) -> dict[str, object]:
        compiled = self.compiled_kernel
        if not self.contract.uses_gpu_occupancy:
            return {
                "name": str(compiled.name),
                "grid": list(self.grid),
                "required_ub_bytes": _required_ub_bytes(compiled),
            }
        registers = int(compiled.n_regs)
        dynamic_shared = int(compiled.metadata.shared)
        static_shared = int(getattr(compiled.metadata, "static_shared", 0))
        shared = dynamic_shared + static_shared
        return {
            "name": str(compiled.name),
            "launch_pdl": bool(getattr(compiled.metadata, "launch_pdl", False)),
            "num_warps": int(compiled.metadata.num_warps),
            "registers_per_thread": registers,
            "shared_memory_bytes": shared,
            "dynamic_shared_memory_bytes": dynamic_shared,
            "static_shared_memory_bytes": static_shared,
            **_spill_resource_report(compiled, self.contract),
            "required_resident_blocks_per_sm": self.contract.resident_blocks_per_sm,
            "resident_registers": registers * int(compiled.metadata.num_warps) * self.contract.warp_size
            * self.contract.resident_blocks_per_sm,
            "resident_shared_memory_bytes": shared * self.contract.resident_blocks_per_sm,
            "global_scratch_bytes": 0 if self._global_scratch is None else self._global_scratch.nbytes,
            "cooperative_grid": bool(getattr(compiled.metadata, "launch_cooperative_grid", False)),
            **({} if self._launch_admission is None else self._launch_admission.report),
            "grid": list(self.grid),
            **({} if self.contract.diagnostic_resources is None
               else self.contract.diagnostic_resources.policy_report),
        }

    def launch(self, *dynamic_arguments: object, stream=None, grid=None) -> None:
        if len(dynamic_arguments) != len(self._dynamic_indices):
            raise RuntimeContractError(
                f"Prepared kernel expects {len(self._dynamic_indices)} dynamic arguments, "
                f"got {len(dynamic_arguments)}.")
        if grid is not None:
            grid = _normalize_grid(grid)
            if (self.contract.requires_grid_wide_sync or self._launch_admission is not None
                    or any(axis > upper for axis, upper in zip(grid, self.grid, strict=True))):
                raise RuntimeContractError("Launch grid exceeds its prepared ordinary resource contract.")
        arguments = list(self._arguments)
        for index, value in zip(self._dynamic_indices, dynamic_arguments, strict=True):
            alignment = self._pointer_alignments.get(index, 1)
            if alignment > 1 and (
                not callable(getattr(value, "data_ptr", None)) or value.data_ptr() % alignment
            ):
                raise RuntimeContractError(
                    f"Prepared argument {index} must retain its compiled {alignment}-byte pointer alignment; "
                    "prepare another specialization for a differently aligned buffer.")
            arguments[index] = value
        if not self.contract.uses_gpu_occupancy and self._allocation_device is not None:
            import torch

            namespace = device_namespace(torch, self._allocation_device)
            with namespace.device(self._allocation_device):
                self._launch(arguments, stream=stream, grid=grid)
        else:
            self._launch(arguments, stream=stream, grid=grid)

    def _launch(self, arguments: Sequence[object], *, stream=None, grid=None) -> None:
        compiled = self.compiled_kernel
        grid = self.grid if grid is None else grid
        direct_session = getattr(self, "_direct_session", None)
        if direct_session is not None:
            if stream is None:
                import torch

                stream_ptr = int(torch.cuda.current_stream(self._allocation_device).cuda_stream)
            else:
                stream_ptr = int(stream_pointer(stream))
            if self._global_scratch is not None:
                if self._scratch_stream is None:
                    self._scratch_stream = stream_ptr
                elif self._scratch_stream != stream_ptr:
                    raise RuntimeContractError(
                        "A prepared kernel with compiler global scratch is bound to its first launch stream; "
                        "prepare another instance for concurrent or different-stream execution.")
            direct_session.launch(arguments, grid, stream_ptr)
            return
        if stream is None:
            from triton.runtime.driver import driver

            device = driver.active.get_current_device()
            stream = driver.active.get_current_stream(device)
        elif hasattr(stream, "npu_stream"):
            stream = stream_handle(stream)
        if self._global_scratch is not None:
            stream_identity = _stream_identity(stream)
            if self._scratch_stream is None:
                self._scratch_stream = stream_identity
            elif self._scratch_stream != stream_identity:
                raise RuntimeContractError(
                    "A prepared kernel with compiler global scratch is bound to its first launch stream; "
                    "prepare another instance for concurrent or different-stream execution.")
        from triton import knobs

        launch_metadata = compiled.launch_metadata(grid, stream, *arguments)
        distributed_arguments = _distributed_launch_arguments()
        launcher = compiled.run if self._launcher is None else self._launcher
        allocation_module = None
        token = None
        if self._global_scratch is not None:
            from triton.runtime import _allocation as allocation_module

            token = allocation_module._allocator.set(self._global_scratch)
        try:
            launcher(
                *grid,
                stream,
                compiled.function,
                compiled.packed_metadata,
                launch_metadata,
                knobs.runtime.launch_enter_hook,
                knobs.runtime.launch_exit_hook,
                *distributed_arguments,
                *arguments,
            )
        finally:
            if token is not None and allocation_module is not None:
                allocation_module._allocator.reset(token)


_BASE_PREPARED_LAUNCH = PreparedKernel.launch
_MISSING_DISTRIBUTED_STATE: tuple[
    weakref.ReferenceType[object],
    tuple[object, ...],
    tuple[weakref.ReferenceType[object], ...],
] | None = None


def _capture_missing_distributed_state():
    runtime_mod = sys.modules.get("triton.runtime")
    if runtime_mod is None:
        return None
    raw_path = getattr(runtime_mod, "__path__", ())
    try:
        runtime_ref = weakref.ref(runtime_mod)
        runtime_path = () if raw_path is None else tuple(raw_path)
        meta_path_refs = tuple(weakref.ref(finder) for finder in tuple(sys.meta_path))
    except TypeError:
        return None
    return (runtime_ref, runtime_path, meta_path_refs)


def _matches_missing_distributed_state(
    state: tuple[
        weakref.ReferenceType[object],
        tuple[object, ...],
        tuple[weakref.ReferenceType[object], ...],
    ],
) -> bool:
    runtime_ref, runtime_path, meta_path_refs = state
    runtime_mod = sys.modules.get("triton.runtime")
    if runtime_mod is None or runtime_ref() is not runtime_mod:
        return False
    raw_path = getattr(runtime_mod, "__path__", ())
    try:
        current_path = () if raw_path is None else tuple(raw_path)
    except TypeError:
        return False
    if current_path != runtime_path:
        return False
    meta_path = tuple(sys.meta_path)
    if len(meta_path) != len(meta_path_refs):
        return False
    return all(ref() is finder for ref, finder in zip(meta_path_refs, meta_path, strict=True))


def _distributed_launch_arguments() -> tuple[object, ...]:
    """Return FlagTree lite-distributed launch handles when that optional module is available."""
    global _MISSING_DISTRIBUTED_STATE
    cached_state = _MISSING_DISTRIBUTED_STATE
    if (
        cached_state is not None
        and "triton.runtime._distributed" not in sys.modules
        and _matches_missing_distributed_state(cached_state)
    ):
        return ()
    try:
        from triton.runtime._distributed import DistributedRtContext
    except ModuleNotFoundError as exc:
        if exc.name != "triton.runtime._distributed":
            raise
        if "triton.runtime._distributed" not in sys.modules:
            _MISSING_DISTRIBUTED_STATE = _capture_missing_distributed_state()
        return ()
    _MISSING_DISTRIBUTED_STATE = None
    distributed = DistributedRtContext()
    if distributed.is_lite_mode:
        return (distributed.comm_ptr, distributed.mem_ptr)
    return ()


def _compiled_pointer_alignments(compiled, arguments):
    """Retain actual JIT pointer facts, without inferring them from dtype lanes.

    A direct prepared launch bypasses Triton's specialization lookup. Rebinding
    a pointer therefore has to preserve the divisibility attached to that
    argument in the compiled AST source. An unspecialized pointer has no such
    requirement. Integer divisibility is a separate scalar specialization.
    """
    direct_alignments = getattr(compiled, "pointer_alignments", None)
    if isinstance(direct_alignments, dict):
        return {
            int(index): int(align)
            for index, align in direct_alignments.items()
            if 0 <= int(index) < len(arguments) and callable(getattr(arguments[int(index)], "data_ptr", None))
        }
    attributes = getattr(getattr(compiled, "src", None), "attrs", {})
    result = {}
    for path, facts in attributes.items():
        if not isinstance(path, tuple) or len(path) != 1:
            continue
        index = path[0]
        if not isinstance(index, int) or not 0 <= index < len(arguments):
            continue
        if not callable(getattr(arguments[index], "data_ptr", None)):
            continue
        for name, value in facts:
            if name == "tt.divisibility":
                result[index] = max(result.get(index, 1), int(value))
    return result


class _PreparedGlobalScratch:
    def __init__(self, storage, buffer, nbytes: int, alignment: int) -> None:
        self.storage = storage
        self.buffer = buffer
        self.nbytes = int(nbytes)
        self.alignment = int(alignment)

    def __call__(self, size: int, alignment: int, stream):
        if int(size) != self.nbytes:
            raise RuntimeContractError(
                f"Compiled launch requested {size} scratch bytes; prepared allocation has {self.nbytes}.")
        if int(alignment) > self.alignment or self.buffer.data_ptr() % int(alignment):
            raise RuntimeContractError(
                f"Compiled launch requested scratch alignment {alignment}; "
                f"prepared allocation guarantees {self.alignment}.")
        return _ScratchBufferView(self.buffer, self.nbytes)


class _ScratchBufferView:
    """Pointer-only view over the prepared scratch allocation.

    The native launcher clears any returned buffer that exposes ``zero_`` or
    ``fill_`` before every cooperative-grid launch.  That clear is redundant
    for this allocation: ``_prepare_global_scratch`` zero-initializes it once,
    and the TLE grid barrier adds exactly ``0x80000000`` per barrier counter
    per launch, so the counter sign bit flips exactly once, at the final
    arrival, and the steady-state counter value stays in ``{0, 0x80000000}``.
    Returning a view without those methods skips the redundant per-launch
    clear while keeping the storage alive through the kept buffer reference.
    ``pre_zeroed`` marks the buffer as already zero-initialized so a cooperative
    launcher can distinguish this intentional opt-out from an allocator that
    simply forgot to clear its scratch (which must be refused, not skipped).
    """

    pre_zeroed = True

    def __init__(self, buffer, nbytes: int) -> None:
        self._buffer = buffer
        self._nbytes = int(nbytes)

    def data_ptr(self) -> int:
        return self._buffer.data_ptr()

    def nbytes(self) -> int:
        return self._nbytes


def _prepare_global_scratch(compiled, arguments: Sequence[object], grid: Sequence[int], *, allocation_device=None):
    metadata = compiled.metadata
    per_program = int(getattr(metadata, "global_scratch_size", 0) or 0)
    if per_program <= 0:
        return None
    num_ctas = int(getattr(metadata, "num_ctas", 1) or 1)
    nbytes = prod(int(value) for value in grid) * num_ctas * per_program
    alignment = max(1, int(getattr(metadata, "global_scratch_align", 1) or 1))
    device = next(
        (
            value.device
            for value in arguments
            if getattr(getattr(value, "device", None), "type", None) in ACCELERATOR_TYPES
        ),
        None,
    )
    try:
        import torch
    except ImportError as error:
        raise RuntimeContractError("Compiler global scratch allocation requires PyTorch.") from error
    if allocation_device is not None:
        # Execution ownership is independent of argument storage: an entry
        # may take only runtime handles or addresses of peer allocations.
        namespace = device_namespace(torch, allocation_device)
        if namespace is None:
            raise RuntimeContractError("Compiler global scratch requires a CUDA or NPU allocation device.")
        device = torch.device(allocation_device)
    if device is None:
        raise RuntimeContractError(
            "Compiler global scratch requires an explicit allocation device or a CUDA or NPU tensor argument."
        )
    # TLE's grid barrier is a reusable sense-reversing counter.  Its atomic
    # protocol preserves the phase bit between barriers, but requires the
    # arrival-count low bits to start at zero.  An uninitialized CUDA
    # allocation can therefore release a subset of CTAs before every owner has
    # published its workspace writes.  Initialize the complete compiler-owned
    # scratch allocation once at prepare time; subsequent launches reuse the
    # phase-safe counter state on the same stream.
    storage = torch.zeros(
        nbytes + alignment - 1, dtype=torch.uint8, device=device
    )
    # ``prepare`` may be followed by a first launch on a different CUDA
    # stream.  Make the one-time counter initialization globally visible
    # before the prepared object is published; steady-state launches remain
    # asynchronous and are still restricted to one stream below.
    synchronize_device(torch, device)
    byte_offset = (-storage.data_ptr()) % alignment
    buffer = storage.narrow(0, byte_offset, nbytes)
    return _PreparedGlobalScratch(storage, buffer, nbytes, alignment)


def prepare_jit_kernel(
    kernel,
    arguments: Sequence[object],
    dynamic_argument_indices: Sequence[int],
    *,
    grid: Sequence[int],
    contract: ResourceContract,
    allocation_device=None,
    **launch_options: object,
) -> PreparedKernel:
    """Compile one JIT specialization, validate resources, and bind statics."""

    requested_warps = int(launch_options.get("num_warps", contract.compute_num_warps))
    if requested_warps != contract.compute_num_warps:
        raise RuntimeContractError(
            f"Launch requests {requested_warps} warps; contract requires {contract.compute_num_warps}.")
    normalized_grid = _normalize_grid(grid)
    context = nullcontext()
    if not contract.uses_gpu_occupancy:
        launch_options.setdefault("num_stages", 1)
        if allocation_device is not None:
            import torch

            context = device_namespace(torch, allocation_device).device(allocation_device)
    with context:
        from flagmega.runtime.backends.triton.precompiled_cubins import (
            active_cubin_bundle,
            active_cubin_recorder,
        )

        bundle = active_cubin_bundle()
        compiled = (
            None
            if bundle is None
            else bundle.load_compiled(kernel, arguments, launch_options, device=allocation_device)
        )
        if compiled is None:
            if getattr(kernel, "is_direct_cubin_proxy", False):
                raise RuntimeContractError(
                    f"Precompiled cubin bundle is missing specialization for {getattr(kernel, '__name__', 'kernel')!r}."
                )
            compiled = kernel.run(
                *arguments,
                grid=normalized_grid,
                warmup=True,
                **launch_options,
            )
            if compiled is None:
                raise RuntimeContractError("Triton compilation returned no compiled kernel.")
            if hasattr(compiled, "result"):
                compiled = compiled.result()
            recorder = active_cubin_recorder()
            if recorder is not None:
                recorder.record(kernel, arguments, launch_options, compiled)
        _validate_resources(compiled, contract, normalized_grid)
        return PreparedKernel(
            compiled,
            arguments,
            dynamic_argument_indices,
            grid=normalized_grid,
            contract=contract,
            allocation_device=allocation_device,
        )


def prepare_compiled_kernel(
    compiled,
    arguments: Sequence[object],
    dynamic_argument_indices: Sequence[int],
    *,
    grid: Sequence[int],
    contract: ResourceContract,
    allocation_device=None,
) -> PreparedKernel:
    """Validate an explicitly selected compiled kernel through ordinary preparation."""
    if compiled is None:
        raise RuntimeContractError("Frozen native preparation requires a compiled kernel.")
    normalized_grid = _normalize_grid(grid)
    _validate_resources(compiled, contract, normalized_grid)
    return PreparedKernel(compiled, arguments, dynamic_argument_indices, grid=normalized_grid,
                          contract=contract, allocation_device=allocation_device)


def _instance_launcher(compiled, admission):
    """The instance-private launcher of an admitted RDNA kernel, else None.

    The compiled kernel's launcher is shared by every instance prepared from
    it; an admitted RDNA mode lives on an instance-private shallow copy (the
    compiled launch function stays shared), so no launch, from any thread,
    changes another instance's mode. Every other kernel resolves
    ``compiled.run`` at launch time, as before.
    """
    if admission is None:
        return None
    import copy

    launcher = copy.copy(compiled.run)
    launcher.launch_cooperative_grid = not admission.ordinary_launch
    return launcher


def _rdna_launch_admission(compiled, grid, allocation_device):
    """Choose HIP cooperative admission or a proven-resident ordinary launch on RDNA."""
    from flagmega.runtime.hal.amd.hal import rdna_resident_launch

    if not getattr(compiled.metadata, "launch_cooperative_grid", False):
        return None
    import torch

    if not torch.version.hip:
        return None
    _ = compiled.run  # materializes the module and function handle
    device = allocation_device if allocation_device is not None else torch.cuda.current_device()
    # The admission belongs to this prepared instance; launch() applies its mode
    # to the shared launcher only for its own calls.
    return rdna_resident_launch(compiled, grid, device)


def _required_ub_bytes(compiled) -> int:
    return (int(getattr(compiled.metadata, "required_ub_bits", 0) or 0) + 7) // 8


def _validate_resources(compiled, contract: ResourceContract, grid: Sequence[int] = (1,)) -> None:
    if not contract.uses_gpu_occupancy:
        metadata = compiled.metadata
        if getattr(getattr(metadata, "target", None), "backend", None) != "npu":
            raise RuntimeContractError("An Ascend resource contract requires an NPU kernel.")
        if hasattr(metadata, "tle_flags_launch_contract"):
            raise RuntimeContractError("Ascend runtime does not support GPU tle_flags_launch_contract metadata.")
        if contract.requires_grid_wide_sync or getattr(metadata, "launch_cooperative_grid", False):
            raise RuntimeContractError("Ascend runtime does not support the GPU grid-wide barrier ABI.")
        # Ascend's metadata.shared is launcher metadata, and its SIMD/Cube
        # launch ABI does not report GPU warp, register, or spill usage.
        ub_bytes = _required_ub_bytes(compiled)
        if ub_bytes > contract.shared_memory_capacity_bytes:
            raise RuntimeContractError(
                f"Compiled kernel requires {ub_bytes} unified-buffer bytes; limit is "
                f"{contract.shared_memory_capacity_bytes}.")
        _ = compiled.run
        return
    # Shared usage is available before driver loading. A failed load may cache
    # an error launcher without initializing the driver register counters.
    # metadata.shared is the launch's dynamic byte count. Static allocation
    # also occupies the CTA/SM budget, without becoming launch dynamic bytes.
    # Backends predating static placement report their entire footprint in shared.
    shared = int(compiled.metadata.shared) + int(getattr(compiled.metadata, "static_shared", 0))
    if shared > contract.shared_memory_capacity_bytes:
        raise RuntimeContractError(
            f"Compiled kernel uses {shared} shared-memory bytes; limit is {contract.shared_memory_capacity_bytes}.")
    resident_shared = shared * contract.resident_blocks_per_sm
    if resident_shared > contract.shared_memory_capacity_bytes:
        raise RuntimeContractError(
            f"Compiled kernel needs {resident_shared} shared-memory bytes for "
            f"{contract.resident_blocks_per_sm} resident block(s); SM capacity is "
            f"{contract.shared_memory_capacity_bytes}.")
    if contract.diagnostic_resources is not None:
        contract.diagnostic_resources.verify_identity(compiled)
    # Materialize the module/function and resource counters without launching.
    _ = compiled.run
    if contract.requires_grid_wide_sync and not contract.cooperative_launch_admission:
        # NOTE: without cooperative-launch admission, the driver gives no
        # guarantee that every CTA in the grid is resident at once. A
        # grid-wide barrier (global-atomic sense-reversing counter, not a
        # cluster/cooperative-group primitive) deadlocks if any CTA is stuck
        # waiting for SM space that a still-unscheduled CTA would free only
        # after passing the same barrier. The one case this is provably safe
        # without admission is launching no more CTAs than there are SMs --
        # every CTA is guaranteed a physical slot, so none can block another.
        if contract.available_sm_count is None:
            raise RuntimeContractError(
                "Kernel requires grid-wide barrier synchronization and this backend has no "
                "cooperative-launch admission API, but no available_sm_count was supplied to "
                "validate that the launch grid fits without oversubscription.")
        num_ctas = int(getattr(compiled.metadata, "num_ctas", 1) or 1)
        total_ctas = prod(int(value) for value in grid) * num_ctas
        if total_ctas > contract.available_sm_count:
            raise RuntimeContractError(
                f"Kernel launches {total_ctas} CTA(s) using grid-wide barrier synchronization, "
                f"but this backend has no cooperative-launch admission API and only "
                f"{contract.available_sm_count} SM(s) are available. Without admission, "
                "oversubscribed CTAs are not guaranteed co-resident and the barrier can deadlock; "
                "reduce the launch grid to at most one CTA per SM.")
    actual_warps = int(compiled.metadata.num_warps)
    if actual_warps < contract.compute_num_warps:
        raise RuntimeContractError(
            f"Compiled kernel has {actual_warps} warps; contract requires at least {contract.compute_num_warps}.")
    registers = int(compiled.n_regs)
    if registers > contract.registers_per_thread_limit:
        raise RuntimeContractError(
            f"Compiled kernel uses {registers} registers/thread; limit is {contract.registers_per_thread_limit}.")
    resident_registers = registers * actual_warps * contract.warp_size * contract.resident_blocks_per_sm
    if resident_registers > contract.register_file_capacity_per_sm:
        raise RuntimeContractError(
            f"Compiled kernel needs at least {resident_registers} registers for "
            f"{contract.resident_blocks_per_sm} resident block(s); SM capacity is "
            f"{contract.register_file_capacity_per_sm}.")
    resources = _spill_resource_report(compiled, contract)
    if contract.diagnostic_resources is not None:
        # Physical limits above and assembler evidence remain mandatory. This
        # verifies an exact reviewed native footprint, never a spill tolerance.
        contract.diagnostic_resources.verify(compiled, resources, _normalize_grid(grid))
    elif contract.forbid_spills and resources["spill_bytes"] > contract.spill_tolerance_bytes:
        raise RuntimeContractError(
            f"Compiled kernel has {resources['spill_store_bytes']} spill-store bytes and "
            f"{resources['spill_load_bytes']} spill-load bytes with {registers} registers/thread, "
            f"{shared} shared-memory bytes, {resources['stack_frame_bytes']} stack-frame bytes, and "
            f"{resources['local_memory_bytes']} local-memory bytes; the contract forbids spills "
            f"beyond {contract.spill_tolerance_bytes} tolerated byte(s).")


def _spill_resource_report(compiled, contract: ResourceContract) -> dict[str, int]:
    metadata = compiled.metadata
    fields = ("stack_frame_bytes", "spill_store_bytes", "spill_load_bytes")
    if not contract.reports_ptxas_resource_fields:
        # COREX's compiler exposes register/shared usage but does not attach
        # NVIDIA ptxas' per-function stack/spill fields; only the aggregate
        # n_spills count is available through the common Triton
        # compiled-kernel wrapper. There is no separate stack-frame/spill
        # breakdown to report, so attribute all of it to spills -- treating
        # it as call-stack usage (like the ptxas path's stack_frame_bytes)
        # would silently exempt genuine COREX register spills from the
        # contract's forbid_spills check.
        if not hasattr(compiled, "n_spills"):
            raise RuntimeContractError(
                "Compiled kernel lacks assembler resource metadata; recompile with a TLE backend "
                "that records per-function stack and spill usage.")
        local_memory_bytes = int(compiled.n_spills) * 4
        report = {field: 0 for field in fields}
        report["spill_store_bytes"] = local_memory_bytes
        report["local_memory_bytes"] = local_memory_bytes
        report["spill_bytes"] = local_memory_bytes
        return report
    if any(not hasattr(metadata, f"ptxas_{field}") for field in fields):
        raise RuntimeContractError(
            "Compiled kernel lacks assembler resource metadata; recompile with a TLE backend "
            "that records per-function stack and spill usage.")
    report = {field: int(getattr(metadata, f"ptxas_{field}")) for field in fields}
    # The NVIDIA driver wrapper returns LOCAL_SIZE_BYTES / sizeof(int), not
    # spill bytes. Keep the historical report key for the *sum of assembler
    # spill-store/load byte counts*, and expose each component explicitly.
    report["local_memory_bytes"] = int(compiled.n_spills) * 4
    report["spill_bytes"] = report["spill_store_bytes"] + report["spill_load_bytes"]
    return report


def _normalize_grid(grid: Sequence[int]) -> tuple[int, int, int]:
    values = tuple(int(value) for value in grid)
    if not values or len(values) > 3 or any(value <= 0 for value in values):
        raise RuntimeContractError(f"Prepared grid must contain one to three positive dimensions, got {values}.")
    return values + (1, ) * (3 - len(values))


def _validate_tle_launch_contract(
    metadata,
    grid: tuple[int, int, int],
    *,
    direct_only: bool = False,
) -> None:
    """Validate flags32 cooperative launch contract without importing Triton when unnecessary."""
    raw = getattr(metadata, "tle_flags_launch_contract", None)
    if raw is None:
        return
    if not direct_only:
        try:
            from triton.experimental.tle.grid_barrier_runtime import validate_launch_contract
        except ImportError:
            pass
        else:
            validate_launch_contract(metadata, grid)
            return
    parts = str(raw).split(":")
    if len(parts) < 2 or parts[0] != "flags32":
        raise ValueError(f"Unsupported tle_flags_launch_contract: {raw!r}")
    dims = tuple(int(v) for v in parts[-1].split("x"))
    if (
        getattr(metadata, "num_ctas", None) != 1
        or tuple(getattr(metadata, "cluster_dims", (1, 1, 1))) != (1, 1, 1)
        or getattr(metadata, "launch_cooperative_grid", None) is not True
    ):
        raise ValueError("flags32 requires a single-CTA cluster and cooperative grid launch")
    if tuple(int(v) for v in grid) != dims:
        raise ValueError(f"flags32 launch grid {grid} does not match compiled grid {dims}")


def _stream_identity(stream: object) -> object:
    value = stream_pointer(stream)
    try:
        return int(value)
    except (TypeError, ValueError):
        return value
