# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device HALs for shipped runtime targets."""

from flagmega.runtime.hal.amd.hal import AmdDeviceHal
from flagmega.runtime.hal.ascend.hal import AscendDeviceHal
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceHal
from flagmega.runtime.hal.base import DeviceProperties as DeviceProperties
from flagmega.runtime.hal.enflame.hal import EnflameDeviceHal
from flagmega.runtime.hal.iluvatar.hal import IluvatarDeviceHal
from flagmega.runtime.hal.nvidia.hal import NvidiaDeviceHal


def builtin_device_hals() -> tuple[DeviceHal, ...]:
    return NvidiaDeviceHal(), AmdDeviceHal(), AscendDeviceHal(), IluvatarDeviceHal(), EnflameDeviceHal()


_BUILTIN_HALS = builtin_device_hals()


def builtin_device_hal(target: str) -> DeviceHal:
    return next((hal for hal in _BUILTIN_HALS if hal.supports_target(target)), BaseDeviceHal())
