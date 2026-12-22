from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

from p6tpt.cli import main


def _request() -> dict[str, object]:
    return {
        "weights": [0.7, 0.1, 0.1, 0.1],
        "supported_basis": [[0.5], [0.5], [0.5], [0.5]],
        "run_lengths": [20],
        "horizon": 5,
        "dependence_ratio": 0.5,
        "alpha": 0.25,
        "spectral_rank": 1,
        "exposure_limit": 0.1,
        "requested_rank": 4,
        "repaired_weights": [0.25, 0.25, 0.25, 0.25],
    }


def test_cli_emits_strict_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "request.json"
    path.write_text(json.dumps(_request()))
    monkeypatch.setattr(sys, "argv", ["p6-audit", str(path)])
    main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["requested_rank"] == 4
    assert payload["geometry_certified"] is False


def test_cli_rejects_unknown_and_missing_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "request.json"
    unknown = _request()
    unknown["silent_override"] = True
    path.write_text(json.dumps(unknown))
    monkeypatch.setattr(sys, "argv", ["p6-audit", str(path)])
    with pytest.raises(ValueError, match="unknown"):
        main()

    missing = _request()
    del missing["requested_rank"]
    path.write_text(json.dumps(missing))
    with pytest.raises(ValueError, match="missing"):
        main()
