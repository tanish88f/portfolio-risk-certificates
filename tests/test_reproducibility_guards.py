"""Guards against silently non-reproducible experiments.

Turn 6c uncovered that three benchmark scripts derived RNG seeds from
``hash()`` applied to tuples containing strings.  Python randomises string
hashing per process (PYTHONHASHSEED), so every run used different seeds.  The
scripts still produced valid random samples, but:

* results could not be reproduced;
* "replicate seeds" were uncontrolled, so reported standard errors understated
  the true run-to-run spread; and
* two runs of an identical design gave Spearman +0.571 (p=0.18) and +0.857
  (p=0.014), which would have supported opposite conclusions.

These tests make the failure mode detectable rather than relying on noticing an
anomaly downstream.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

#: ``hash()`` on an int or float IS stable across processes; only str/bytes are
#: randomised.  The cheap, safe rule is to ban hash() from seed expressions
#: entirely and require an explicit stable digest.
_SEED_HASH = re.compile(r"seed\s*=.*\bhash\s*\(|random_state\s*=.*\bhash\s*\(|"
                        r"default_rng\s*\(.*\bhash\s*\(")


def _script_files() -> list[Path]:
    return sorted(SCRIPTS.glob("*.py")) if SCRIPTS.is_dir() else []


def test_scripts_directory_exists() -> None:
    assert _script_files(), "expected experiment scripts under scripts/"


@pytest.mark.parametrize("path", _script_files(), ids=lambda p: p.name)
def test_no_seed_derived_from_builtin_hash(path: Path) -> None:
    """Seeds must not come from hash(); it is process-randomised for strings."""

    offenders = [
        f"{path.name}:{i}: {line.strip()}"
        for i, line in enumerate(path.read_text().splitlines(), 1)
        if _SEED_HASH.search(line)
    ]
    assert not offenders, (
        "RNG seeds derived from builtin hash() are not reproducible across "
        "processes. Use a stable digest (zlib.crc32 / hashlib) instead:\n"
        + "\n".join(offenders)
    )


def test_stable_seed_helper_is_deterministic() -> None:
    """The replacement helper must be a pure function of its inputs."""

    import zlib

    def stable_seed(*parts: object) -> int:
        return zlib.crc32("|".join(map(str, parts)).encode()) % 2_000_000_000

    # Known-answer test: pins the value, so a change of algorithm is visible
    # rather than silently reshuffling every experiment's seeds.
    assert stable_seed("AR", 400, True) == 973201262
    assert stable_seed("AR", 400, True) == stable_seed("AR", 400, True)
    assert stable_seed("AR", 400, True) != stable_seed("AR", 400, False)
