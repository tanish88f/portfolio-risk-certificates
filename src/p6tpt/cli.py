"""Minimal JSON-in/JSON-out interface for a Portfolio Support Audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audit import audit_portfolio
from .support import support_budget


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the legacy P6/TPT dimension/geometry diagnostic audit"
    )
    parser.add_argument("input", type=Path, help="JSON audit request")
    parser.add_argument("--output", type=Path, help="write JSON result instead of stdout")
    args = parser.parse_args()

    request = json.loads(args.input.read_text())
    allowed = {
        "weights",
        "supported_basis",
        "run_lengths",
        "horizon",
        "dependence_ratio",
        "alpha",
        "spectral_rank",
        "exposure_limit",
        "requested_rank",
        "repaired_weights",
        "projector_error_bound",
        "unsupported_variance_bound",
    }
    unknown = sorted(set(request) - allowed)
    if unknown:
        raise ValueError(f"unknown audit request fields: {unknown}")
    required = {
        "weights",
        "supported_basis",
        "run_lengths",
        "horizon",
        "dependence_ratio",
        "alpha",
        "spectral_rank",
        "requested_rank",
    }
    missing = sorted(required - set(request))
    if missing:
        raise ValueError(f"missing required audit request fields: {missing}")
    weights = np.asarray(request["weights"], dtype=float)
    basis = np.asarray(request["supported_basis"], dtype=float)
    rank_budget = support_budget(
        ambient_dimension=weights.size,
        run_lengths=request["run_lengths"],
        horizon=request["horizon"],
        dependence_ratio=request["dependence_ratio"],
        alpha=request["alpha"],
        spectral_rank=request["spectral_rank"],
    )
    result = audit_portfolio(
        weights,
        basis,
        rank_budget,
        # Protocol v0.3: geometry is a disclosure, so the CLI can issue an
        # audit without a limit.  The default 1.0 fires no breach flag while
        # phi, psi and the unsupported norm are still reported in full.  Under
        # v0.2 this field was required and the CLI refused to emit any record
        # without it -- a geometry quantity vetoing issuance of a diagnostic.
        exposure_limit=request.get("exposure_limit", 1.0),
        requested_rank=request["requested_rank"],
        repaired_weights=request.get("repaired_weights"),
        projector_error_bound=request.get("projector_error_bound"),
        unsupported_variance_bound=request.get("unsupported_variance_bound"),
    ).to_dict()
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
