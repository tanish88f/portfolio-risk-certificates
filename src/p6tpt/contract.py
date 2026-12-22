"""Immutable decision-contract provenance for covariance-risk claims."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from datetime import datetime, timezone
import re
from typing import Any


_PAYOFF_TYPES = {
    "additive_log_return",
    "daily_rebalanced_pnl",
    "compounded_buy_and_hold",
    "stopped_additive_pnl",
}


def _nonempty(name: str, value: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{name} must be non-empty")
    return text


def _sha256_reference(name: str, value: str) -> str:
    text = _nonempty(name, value).lower()
    digest = text[7:] if text.startswith("sha256:") else text
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    return digest


@dataclass(frozen=True)
class DecisionContract:
    """The estimand, information set, and policy to which evidence applies.

    Hash fields deliberately bind the certificate to data vintage, universe
    representation, state algorithm, feasible decision class, and estimator.
    Changing any of them creates a different contract rather than silently
    recycling an old support claim.
    """

    as_of: str
    horizon: int
    payoff_type: str
    stopping_rule: str
    state_rule_hash: str
    universe_hash: str
    data_vintage_hash: str
    estimator_hash: str
    evaluation_design_hash: str
    feasible_set_hash: str
    state_label: str = "unconditional"
    confidence_family_alpha: float = 0.05
    version: str = "dcqsl-0.2"

    def __post_init__(self) -> None:
        for name in ("as_of", "stopping_rule", "state_label", "version"):
            object.__setattr__(self, name, _nonempty(name, getattr(self, name)))
        as_of_text = self.as_of.replace("Z", "+00:00")
        try:
            parsed_as_of = datetime.fromisoformat(as_of_text)
        except ValueError as exc:
            raise ValueError("as_of must be an ISO-8601 timestamp") from exc
        if parsed_as_of.tzinfo is None:
            raise ValueError("as_of must include a timezone")
        canonical_as_of = (
            parsed_as_of.astimezone(timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
        object.__setattr__(self, "as_of", canonical_as_of)
        if self.version != "dcqsl-0.2":
            raise ValueError("version must equal dcqsl-0.2")
        for name in (
            "state_rule_hash",
            "universe_hash",
            "data_vintage_hash",
            "estimator_hash",
            "evaluation_design_hash",
            "feasible_set_hash",
        ):
            object.__setattr__(self, name, _sha256_reference(name, getattr(self, name)))
        if int(self.horizon) < 1:
            raise ValueError("horizon must be positive")
        object.__setattr__(self, "horizon", int(self.horizon))
        payoff = _nonempty("payoff_type", self.payoff_type)
        if payoff not in _PAYOFF_TYPES:
            raise ValueError(f"payoff_type must be one of {sorted(_PAYOFF_TYPES)}")
        object.__setattr__(self, "payoff_type", payoff)
        alpha = float(self.confidence_family_alpha)
        if not 0.0 < alpha < 1.0:
            raise ValueError("confidence_family_alpha must lie strictly in (0, 1)")
        object.__setattr__(self, "confidence_family_alpha", alpha)

    def to_dict(self, *, include_fingerprint: bool = True) -> dict[str, Any]:
        result = asdict(self)
        if include_fingerprint:
            result["fingerprint"] = self.fingerprint
        return result

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(payload).hexdigest()


def alpha_spending_confidence(
    family_alpha: float,
    *,
    decision_index: int,
    family_size: int = 1,
) -> float:
    """Return a Bonferroni/``1/t^2`` marginal confidence level.

    The schedule allocates ``alpha_t = alpha * 6/(pi^2 (t+1)^2)`` over an
    unbounded sequence of decision times, then Bonferroni-splits each date over
    a finite sealed candidate family.  The total nominal error allocation is at
    most ``family_alpha``.  This accounting does not by itself repair invalid
    pointwise intervals or dependence between training and evaluation data.
    """

    alpha = float(family_alpha)
    index = int(decision_index)
    size = int(family_size)
    if not 0.0 < alpha < 1.0:
        raise ValueError("family_alpha must lie strictly in (0, 1)")
    if index < 0:
        raise ValueError("decision_index cannot be negative")
    if size < 1:
        raise ValueError("family_size must be positive")
    marginal_alpha = alpha * 6.0 / (3.141592653589793**2 * (index + 1) ** 2 * size)
    return 1.0 - marginal_alpha
