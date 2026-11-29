import math
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PAGES = sorted(p.name for p in (ROOT / "pages").glob("*.py"))


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    at.switch_page(f"pages/{page}").run()
    assert not at.exception, at.exception


def test_metrics_sane():
    from sslab.params import defaults, PRESETS
    from sslab.metrics import evaluate_P
    for name, over in PRESETS.items():
        P = defaults() | over
        m = evaluate_P(P)
        assert all(math.isfinite(m[k]) or k == "accuracy_ratio" for k in ("bias_pp", "noise_pp", "cycle_s")), name
    m = evaluate_P(defaults())
    assert m["accuracy_ratio"] < 1.0
