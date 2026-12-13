"""A calculation that fails must be reported, never silently left out of the results."""
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from modules import advisor, review as R
from modules.pdf_generator import PDFReportGenerator
from modules.statistics import StatisticalAnalyzer

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n),
                         "z": rng.normal(size=n), "g": rng.choice(["a", "b", "c"], n)})


def test_clean_data_reports_no_problems():
    a = StatisticalAnalyzer()
    a.run_all(_data())
    assert a.problems == []


def test_failed_section_is_reported(monkeypatch):
    a = StatisticalAnalyzer()

    def normality_tests(*args, **kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(a, "normality_tests", normality_tests)
    res = a.run_all(_data())
    assert res["normality"].empty
    assert any(p.startswith("Normality tests (whole section)") and "broken" in p for p in a.problems)
    assert not res["anova"].empty          # the other tests still ran


def test_failed_pair_is_reported(monkeypatch):
    import modules.statistics as S

    def bad_pearson(*args, **kwargs):
        raise FloatingPointError("overflow")

    monkeypatch.setattr(S, "pearsonr", bad_pearson)
    a = StatisticalAnalyzer()
    a.run_all(_data())
    assert any("Pearson correlation between" in p and "FloatingPointError" in p for p in a.problems)


def test_problems_reset_between_runs(monkeypatch):
    a = StatisticalAnalyzer()
    monkeypatch.setattr(a, "vif_scores", lambda *_: (_ for _ in ()).throw(ValueError("x")))
    a.run_all(_data())
    assert a.problems
    monkeypatch.undo()
    a.run_all(_data())
    assert a.problems == []


def test_advisor_says_when_levene_could_not_run(monkeypatch):
    def bad_levene(*args, **kwargs):
        raise ValueError("no")

    monkeypatch.setattr(advisor.stats, "levene", bad_levene)
    out = advisor.group_comparisons(_data(120))
    assert not out.empty
    text = " ".join(out.astype(str).to_numpy().ravel())
    assert "could not be computed" in text and "variances are similar" not in text


def test_review_reports_a_diagnostic_it_could_not_run(monkeypatch):
    import statsmodels.stats.diagnostic as D

    def bad_bp(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(D, "het_breuschpagan", bad_bp)
    findings = R.regression_diagnostics(_data(120)[["x", "y", "z"]], target="z")
    assert any("Breusch-Pagan" in f["Finding"] and "could not be run" in f["Finding"] for f in findings)


def test_pdf_says_when_a_chart_could_not_be_drawn():
    gen = PDFReportGenerator()
    elements = gen._visualizations_section([object()])      # not a matplotlib figure
    texts = [getattr(e, "text", "") for e in elements]
    assert any("could not be drawn" in t for t in texts)


def test_statistical_tests_tab_shows_problems():
    at = AppTest.from_file(APP, default_timeout=240).run()
    next(b for b in at.button if "Load Sample Dataset" in b.label).click(); at.run()
    for key in ("preprocess_btn", "run_stats_btn"):
        next(b for b in at.button if b.key == key).click(); at.run(timeout=240)
    assert not [w for w in at.warning if "could not be computed" in w.value]
    at.session_state["stats_problems"] = ["Levene test for 'a' and 'b' (ValueError: test)"]
    at.run(timeout=240)
    assert [w for w in at.warning if "1 test could not be computed" in w.value]
    assert not at.exception
