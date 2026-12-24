# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PyFTT target facade for an Enflame GCU400 machine."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import Placement
from flagmega.targets.enflame.capability import EnflameGcu400Capability
from flagmega.targets.enflame.machine import EnflameGcu400Machine
from flagmega.targets.ftt.options import FttTargetOptions
from flagmega.targets.ftt.pyftt import PyFttTarget


class EnflameGcu400Target(PyFttTarget):
    """FlagMega PyFTT target selecting GCU400-compatible Triton kernels."""

    name = "enflame-gcu400"
    policy_version = "pyftt-enflame-gcu400/v1"

    def __init__(
        self,
        capability: EnflameGcu400Capability | None = None,
        *,
        options: FttTargetOptions | None = None,
        triton_implementation_model=None,
        **policies,
    ):
        machine = EnflameGcu400Machine(
            capability, implementation_model=triton_implementation_model
        )
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=options or machine.default_ftt_options(),
            triton_implementation_model=triton_implementation_model,
            **policies,
        )

    def with_placement(self, placement: Placement) -> EnflameGcu400Target:
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        return type(self)(
            self.machine.capability,
            options=replace(self.options, placements=(placement,)),
            triton_implementation_model=self.triton_implementation_model,
        )
