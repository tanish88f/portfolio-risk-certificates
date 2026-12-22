"""Contract-bound evidence objects for dimension and projector diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .contract import DecisionContract
from .exposure import orthonormal_basis
from .support import SupportBudget


_ASSURANCE_SOURCES = {"diagnostic", "raw-pipeline-covered", "structural-exact"}


def _array_digest(array: NDArray[np.float64]) -> str:
    canonical = np.array(array, dtype="<f8", copy=True, order="C")
    # Projectors formed from two bases of the same subspace differ at roundoff
    # level.  Canonicalize below the audit's numerical precision so evidence is
    # bound to the subspace rather than an SVD sign/internal rotation.
    canonical = np.round(canonical, decimals=14)
    canonical[canonical == 0.0] = 0.0
    payload = f"{canonical.shape}:".encode("ascii") + canonical.tobytes(order="C")
    return sha256(payload).hexdigest()


@dataclass(frozen=True)
class DimensionEvidence:
    """Immutable binding of dimension supply, projector, contract, and assurance."""

    contract_fingerprint: str
    budget: SupportBudget
    basis_rows: tuple[tuple[float, ...], ...]
    projector_error_bound: float | None
    assurance_source: str
    method: str
    projector_fingerprint: str
    evidence_fingerprint: str

    @property
    def basis(self) -> NDArray[np.float64]:
        return np.asarray(self.basis_rows, dtype=float)

    def to_dict(self, *, include_basis: bool = False) -> dict[str, Any]:
        result = asdict(self)
        budget = self.budget.to_dict()
        budget["run_lengths"] = list(self.budget.run_lengths)
        result["budget"] = budget
        result["basis_rows"] = [list(row) for row in self.basis_rows] if include_basis else None
        return result


def create_dimension_evidence(
    contract: DecisionContract,
    budget: SupportBudget,
    supported_basis: ArrayLike,
    *,
    projector_error_bound: float | None = None,
    assurance_source: str = "diagnostic",
    method: str = "conditional-rank-and-projector-diagnostic",
) -> DimensionEvidence:
    """Create a contract-bound rank/projector evidence record.

    Only ``raw-pipeline-covered`` and ``structural-exact`` sources can make
    geometry certified in the solvency audit. A selected-row bootstrap can
    carry an error diagnostic but must retain the ``diagnostic`` label.
    """

    basis = orthonormal_basis(
        supported_basis,
        ambient_dimension=budget.ambient_dimension,
    )
    if basis.shape[1] != budget.supported_rank:
        raise ValueError("supported basis rank must equal budget.supported_rank")
    source = str(assurance_source).strip()
    if source not in _ASSURANCE_SOURCES:
        raise ValueError(f"assurance_source must be one of {sorted(_ASSURANCE_SOURCES)}")
    method_text = str(method).strip()
    if not method_text:
        raise ValueError("method must be non-empty")
    error = None if projector_error_bound is None else float(projector_error_bound)
    if error is not None and (not np.isfinite(error) or not 0.0 <= error <= 1.0):
        raise ValueError("projector_error_bound must be finite and lie in [0, 1]")
    if source == "raw-pipeline-covered" and error is None:
        raise ValueError("raw-pipeline-covered evidence requires an error bound")
    if source == "structural-exact" and error != 0.0:
        raise ValueError("structural-exact evidence requires projector_error_bound=0")

    projector_hash = _array_digest(basis @ basis.T)
    payload = {
        "contract_fingerprint": contract.fingerprint,
        "budget": budget.to_dict(),
        "projector_fingerprint": projector_hash,
        "projector_error_bound": error,
        "assurance_source": source,
        "method": method_text,
    }
    evidence_hash = sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return DimensionEvidence(
        contract_fingerprint=contract.fingerprint,
        budget=budget,
        basis_rows=tuple(tuple(float(value) for value in row) for row in basis),
        projector_error_bound=error,
        assurance_source=source,
        method=method_text,
        projector_fingerprint=projector_hash,
        evidence_fingerprint=evidence_hash,
    )
