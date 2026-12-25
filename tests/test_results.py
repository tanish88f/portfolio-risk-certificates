"""The saved arrays behind the tables are complete and reproduce from their seeds."""
import json
from pathlib import Path

import numpy as np

import experiments as ex

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_saved_pools_are_complete():
    pools = ex.load_pools(RESULTS / "comparison_markets.npz", [c for c, _ in ex.COMPARISON_CELLS])
    assert all(len(v) == ex.POOLS and all(len(a) > 400 for a in v) for v in pools.values())
    assert len(ex.load_table(RESULTS / "boundary_markets.csv")) == 4000
    assert set(json.loads((RESULTS / "coverage.json").read_text())) == set(ex.COVERAGE_CELLS)


def test_first_saved_markets_regenerate():
    for label, spec in ex.COMPARISON_CELLS:
        fresh = ex.comparison_pool(label, spec, 0, size=3)
        saved = ex.load_pools(RESULTS / "comparison_markets.npz", [c for c, _ in ex.COMPARISON_CELLS])[label][0][:3]
        assert np.allclose(fresh, saved, rtol=1e-6, atol=1e-10)     # saved in single precision
