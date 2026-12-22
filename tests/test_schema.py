import json
from pathlib import Path

import jsonschema
import numpy as np

from p6tpt.audit import audit_portfolio
from p6tpt.contract import DecisionContract
from p6tpt.evidence import create_dimension_evidence
from p6tpt.certificate import fixed_weight_diversification_gain_certificate
from p6tpt.solvency import epistemic_solvency_audit
from p6tpt.support import support_budget


def test_audit_output_satisfies_machine_contract() -> None:
    budget = support_budget(
        ambient_dimension=3,
        run_lengths=(12,),
        horizon=3,
        dependence_ratio=0.5,
        alpha=0.5,
        spectral_rank=1,
    )
    audit = audit_portfolio(
        np.array([0.6, 0.2, 0.2]),
        np.ones((3, 1)) / np.sqrt(3.0),
        budget,
        exposure_limit=0.1,
        requested_rank=3,
    )
    schema_path = Path(__file__).parents[1] / "schemas" / "portfolio_support_audit.schema.json"
    schema = json.loads(schema_path.read_text())
    jsonschema.validate(audit.to_dict(), schema)


def test_decision_contract_and_solvency_output_satisfy_machine_contracts() -> None:
    contract = DecisionContract(
        as_of="2026-07-19T00:00:00Z",
        horizon=1,
        payoff_type="daily_rebalanced_pnl",
        stopping_rule="one-period",
        state_rule_hash="a" * 64,
        universe_hash="b" * 64,
        data_vintage_hash="c" * 64,
        estimator_hash="d" * 64,
        evaluation_design_hash="f" * 64,
        feasible_set_hash="e" * 64,
    )
    samples = np.random.default_rng(9).normal(size=(2_000, 3))
    candidate = np.full(3, 1.0 / 3.0)
    benchmark = np.array([1.0, 0.0, 0.0])
    gain = fixed_weight_diversification_gain_certificate(
        samples,
        candidate,
        benchmark,
        max_lag=0,
        weights_data_independent=True,
        dependence_policy_validated=True,
        contract_fingerprint=contract.fingerprint,
    )
    solvency = epistemic_solvency_audit(
        contract,
        candidate,
        gain_certificate=gain,
        benchmark_weights=benchmark,
    )
    dimension_budget = support_budget(
        ambient_dimension=3,
        run_lengths=(100,),
        horizon=1,
        dependence_ratio=1.0,
        alpha=0.25,
        spectral_rank=1,
    )
    dimension_evidence = create_dimension_evidence(
        contract,
        dimension_budget,
        np.eye(3, 1),
    )
    schema_root = Path(__file__).parents[1] / "schemas"
    jsonschema.validate(
        contract.to_dict(),
        json.loads((schema_root / "decision_contract.schema.json").read_text()),
    )
    jsonschema.validate(
        solvency.to_dict(),
        json.loads((schema_root / "epistemic_solvency_audit.schema.json").read_text()),
    )
    jsonschema.validate(
        dimension_evidence.to_dict(),
        json.loads((schema_root / "dimension_evidence.schema.json").read_text()),
    )


def test_example_request_satisfies_input_schema() -> None:
    root = Path(__file__).parents[1]
    request = json.loads((root / "examples" / "audit_request.json").read_text())
    schema = json.loads((root / "schemas" / "audit_request.schema.json").read_text())
    jsonschema.validate(request, schema)
