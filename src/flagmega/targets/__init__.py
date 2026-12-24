# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega target registry."""

from importlib import import_module
from threading import RLock

from flagmega.targets.core.base import (
    Target,
    get_target,
    register_target,
    target_names,
)

_EXPORT_MODULES = {
    "EspressifEsp32p4Capability": "flagmega.targets.espressif.esp32p4.capability",
    "EspressifEsp32p4Machine": "flagmega.targets.espressif.esp32p4.machine",
    "EspressifEsp32p4Target": "flagmega.targets.espressif.esp32p4.target",
    "ASCEND_910B_20AIC": "flagmega.targets.core.topology",
    "ASCEND_910B_24AIC": "flagmega.targets.core.topology",
    "ASCEND_910C_24AIC": "flagmega.targets.core.topology",
    "AmdGfx1100Target": "flagmega.targets.amd.gfx1100.target",
    "AmdGfx1201Target": "flagmega.targets.amd.gfx1201.target",
    "Ascend910Capability": "flagmega.targets.ascend",
    "Ascend910Machine": "flagmega.targets.ascend",
    "Ascend910Target": "flagmega.targets.ascend.c220.target",
    "DEVICE_TOPOLOGY_SCHEMA": "flagmega.targets.core.topology",
    "DeviceTopologyProfile": "flagmega.targets.core.topology",
    "EnflameGcu400Capability": "flagmega.targets.enflame.capability",
    "EnflameGcu400Machine": "flagmega.targets.enflame.machine",
    "EnflameGcu400Target": "flagmega.targets.enflame.gcu400.target",
    "FttTarget": "flagmega.targets.ftt.ftt",
    "FttTargetMachine": "flagmega.targets.core.machine",
    "FttTargetOptions": "flagmega.targets.ftt.options",
    "H20_SXM_78SM": "flagmega.targets.core.topology",
    "H800_SXM_132SM": "flagmega.targets.core.topology",
    "IluvatarBiV150Capability": "flagmega.targets.iluvatar.capability",
    "IluvatarBiV150Machine": "flagmega.targets.iluvatar.machine",
    "IluvatarBiV150Target": "flagmega.targets.iluvatar.bi_v150.target",
    "IluvatarTargetConfig": "flagmega.targets.iluvatar.machine",
    "NvidiaSm120Machine": "flagmega.targets.nvidia.sm120.target",
    "NvidiaSm120Target": "flagmega.targets.nvidia.sm120.target",
    "NvidiaSm89Machine": "flagmega.targets.nvidia.machine",
    "NvidiaSm89Target": "flagmega.targets.nvidia.sm89.target",
    "NvidiaSm90Machine": "flagmega.targets.nvidia.machine",
    "NvidiaSm90Target": "flagmega.targets.nvidia.sm90.target",
    "PyFttTarget": "flagmega.targets.ftt.pyftt",
    "PyFttTargetOptions": "flagmega.targets.ftt.options",
    "RTX_4090_128SM": "flagmega.targets.core.topology",
    "RTX_5060TI_36SM": "flagmega.targets.core.topology",
    "RTX_5090_170SM": "flagmega.targets.core.topology",
    "Sm120Capability": "flagmega.targets.nvidia.sm120.target",
    "Sm90Capability": "flagmega.targets.nvidia.sm90.target",
    "bound_transfer_pipeline_to_shared_memory": "flagmega.targets.core.topology",
    "cost_model_from_topology": "flagmega.targets.core.topology",
    "default_cooperative_placement": "flagmega.targets.core.topology",
    "detect_device_topology": "flagmega.targets.core.topology",
    "detect_device_topology_for_target": "flagmega.targets.core.topology",
    "resolve_device_topology": "flagmega.targets.core.topology",
    "topology_preset_names": "flagmega.targets.core.topology",
}

_BUILTIN_TARGETS = (
    "EspressifEsp32p4Target",
    "NvidiaSm90Target",
    "NvidiaSm120Target",
    "IluvatarBiV150Target",
    "EnflameGcu400Target",
    "NvidiaSm89Target",
    "AmdGfx1100Target",
    "AmdGfx1201Target",
    "Ascend910Target",
)
_BUILTIN_TARGETS_LOCK = RLock()
_BUILTIN_TARGETS_REGISTERED = False


def _register_builtin_targets() -> None:
    global _BUILTIN_TARGETS_REGISTERED
    with _BUILTIN_TARGETS_LOCK:
        if _BUILTIN_TARGETS_REGISTERED:
            return
        targets = tuple(__getattr__(name)() for name in _BUILTIN_TARGETS)
        for target in targets:
            register_target(target)
        _BUILTIN_TARGETS_REGISTERED = True


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


__all__ = [
    "EspressifEsp32p4Capability",
    "EspressifEsp32p4Machine",
    "EspressifEsp32p4Target",
    "ASCEND_910B_20AIC",
    "ASCEND_910B_24AIC",
    "ASCEND_910C_24AIC",
    "Ascend910Capability",
    "Ascend910Machine",
    "Ascend910Target",
    "DEVICE_TOPOLOGY_SCHEMA",
    "DeviceTopologyProfile",
    "EnflameGcu400Capability",
    "EnflameGcu400Machine",
    "EnflameGcu400Target",
    "H800_SXM_132SM",
    "H20_SXM_78SM",
    "RTX_4090_128SM",
    "RTX_5060TI_36SM",
    "RTX_5090_170SM",
    "bound_transfer_pipeline_to_shared_memory",
    "cost_model_from_topology",
    "default_cooperative_placement",
    "detect_device_topology",
    "detect_device_topology_for_target",
    "resolve_device_topology",
    "topology_preset_names",
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "IluvatarTargetConfig",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "FttTarget",
    "PyFttTarget",
    "NvidiaSm89Machine",
    "NvidiaSm90Target",
    "NvidiaSm90Machine",
    "NvidiaSm120Target",
    "NvidiaSm120Machine",
    "Sm120Capability",
    "Sm90Capability",
    "Target",
    "get_target",
    "register_target",
    "target_names",
]
