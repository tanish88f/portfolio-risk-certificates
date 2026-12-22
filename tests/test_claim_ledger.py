import json
from pathlib import Path

import jsonschema


ROOT = Path(__file__).parents[1]


def _load_ledger():
    return json.loads((ROOT / "configs" / "claim_ledger.v1.json").read_text())


def test_claim_ledger_satisfies_machine_schema():
    ledger = _load_ledger()
    schema = json.loads(
        (ROOT / "schemas" / "claim_ledger.schema.json").read_text()
    )

    jsonschema.validate(ledger, schema)


def test_claim_ids_are_unique_and_language_is_noncontradictory():
    claims = _load_ledger()["claims"]
    claim_ids = [claim["claim_id"] for claim in claims]

    assert len(claim_ids) == len(set(claim_ids))
    for claim in claims:
        assert claim["allowed_public_language"] != claim["forbidden_public_language"]


def test_every_claim_artifact_reference_resolves():
    claims = _load_ledger()["claims"]
    for claim in claims:
        for field in ("supporting_artifacts", "adverse_artifacts"):
            for reference in claim[field]:
                path = reference.split("#", 1)[0]
                assert (ROOT / path).is_file(), (claim["claim_id"], field, reference)


def test_positive_statuses_have_supporting_artifacts():
    claims = _load_ledger()["claims"]
    for claim in claims:
        if claim["status"].startswith("supported"):
            assert claim["supporting_artifacts"], claim["claim_id"]
