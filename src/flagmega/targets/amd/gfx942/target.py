# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT target facade for an AMD CDNA3 (gfx942 / Instinct MI300X) machine."""

from __future__ import annotations

from flagmega.ir import Placement
from flagmega.targets.amd.machine import AmdGfx942Machine
from flagmega.targets.core.topology import DeviceTopologyProfile, _reconfigure_topology_target
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget


class AmdGfx942Target(PyFttTarget):
    name = "amd-gfx942"
    policy_version = "pyftt-amd-gfx942/v0"
    codegen_platform = "amd"
    codegen_architecture = "gfx942"

    def __init__(
        self,
        capability=None,
        *,
        topology: DeviceTopologyProfile | str | None = None,
        options: FttTargetOptions | None = None,
        triton_implementation_model=None,
        **policies,
    ) -> None:
        self._explicit_placement = options is not None
        machine = AmdGfx942Machine(
            capability,
            topology=topology,
            implementation_model=triton_implementation_model,
        )
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            triton_implementation_model=triton_implementation_model,
            **policies,
        )

    def with_placement(self, placement: Placement) -> AmdGfx942Target:
        """Return the same CDNA3 policy with one explicit block placement."""
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return _reconfigure_topology_target(self, self.machine.topology, placement=placement)

    def with_topology(self, topology: DeviceTopologyProfile | str) -> AmdGfx942Target:
        """Rebind the CDNA3 machine topology profile and default placement."""
        return _reconfigure_topology_target(self, topology)
