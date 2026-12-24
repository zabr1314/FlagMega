#!/usr/bin/env python3
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compile and verify the Q4_0 batch-one decode artifact for Ascend 910."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DEFAULT_DECISIONS = HERE / "tir_decisions.py"


def run(*args):
    command = [sys.executable, "-m", "flagmega", *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the first Q4_0 GGUF shard")
    parser.add_argument("--topology", default="ascend-910c-24aic")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decisions", default=str(DEFAULT_DECISIONS) if DEFAULT_DECISIONS.is_file() else "none")
    parser.add_argument("--rdata-cache-dir", type=Path)
    parser.add_argument("--checkpoint-integrity-report", type=Path, help="Optional completed SHA-256 audit")
    args = parser.parse_args()

    target = ("--target", "ascend-910", "--topology", args.topology, "--codegen-backend", "triton")
    model = ("--model", args.checkpoint, "--full-model")
    cache = []
    if args.rdata_cache_dir is not None:
        cache.extend(("--rdata-cache-dir", args.rdata_cache_dir))
    if args.checkpoint_integrity_report is not None:
        cache.extend(("--checkpoint-integrity-report", args.checkpoint_integrity_report))
    emit = (*target, *cache, "--emit-executable", "--dump-stages", "none", "--output", args.output)
    try:
        if args.decisions.lower() == "none":
            run("compile", *model, *emit)
        else:
            with tempfile.TemporaryDirectory(prefix="flagmega-ascend-") as temporary:
                proposal = Path(temporary) / "proposal"
                run("compile", *model, *target, "--stop-after", "propose-tir", "--dump-stages", "none",
                    "--output", proposal)
                proposal_ir = proposal / "ir" / "final.py"
                run("verify", proposal_ir, "--expect-stage", "selected_tir_variants", "--expect-dialect", "high_level")
                selected = Path(temporary) / "selected.py"
                run("stage", "lower-tir", "--input", proposal_ir, *target,
                    "--decisions", Path(args.decisions).expanduser(), "--output", selected)
                run("verify", selected, "--expect-stage", "selected_tir", "--expect-dialect", "semantic_tir")
                run("resume", "--input", selected, "--checkpoint", args.checkpoint, *emit)
        run("artifact", "verify", args.output)
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
