# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD FlagMega target machine package (RDNA and CDNA)."""

from flagmega.targets.amd.capability import (
    AmdCapability,
    gfx942_capability,
    gfx1100_capability,
    gfx1151_capability,
    gfx1201_capability,
)
from flagmega.targets.amd.machine import (
    AmdGfx942Machine,
    AmdGfx1100Machine,
    AmdGfx1151Machine,
    AmdGfx1201Machine,
)

__all__ = [
    "AmdCapability",
    "gfx942_capability",
    "gfx1100_capability",
    "gfx1151_capability",
    "gfx1201_capability",
    "AmdGfx942Machine",
    "AmdGfx1100Machine",
    "AmdGfx1151Machine",
    "AmdGfx1201Machine",
]
