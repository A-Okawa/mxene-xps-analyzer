"""Analysis-quality evaluation (fit_quality) and the related import / input checks.

All spectra here are ARTIFICIAL (generated in the test with a fixed seed); no measured data are used.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from mxene_xps import dataset as ds
from mxene_xps.fit_quality import QC_DEFAULTS, evaluate_fit, multistart, runs_test, trace
from mxene_xps.fitting import component_curve, fit_core_level, shirley_background, shirley_background_info
from mxene_xps.identifiability import assess
from mxene_xps.io import parse_phi_multiregion, parse_two_column
from mxene_xps.models import FitComponent
from mxene_xps.quantification import QuantOptions, quantify_sample

X = np.round(np.arange(280.0, 296.001, 0.1), 3)        # ascending BE, 161 points


def _comps(c1=284.0, c2=289.0):
    """Two well-separated singlets (artificial model for these tests only)."""
    return [FitComponent("A", "C 1s", "single", c1, (c1 - 1.0, c1 + 1.0), 1.2, (0.6, 2.4), "framework_C", "test", interpretation="artificial test component"),
            FitComponent("B", "C 1s", "single", c2, (c2 - 1.0, c2 + 1.0), 1.4, (0.6, 2.4), "other", "test", interpretation="artificial test component")]


def _spectrum(noise=10.0, seed=0, areas=(6000.0, 2000.0), step=(1000.0, 1300.0), x=X):
    rng = np.random.default_rng(seed)
    comps = _comps()
    y = np.linspace(step[0], step[1], len(x))
    for c, a in zip(comps, areas):
        y = y + component_curve(x, c, c.center, c.fwhm, 0.3, a)
    return y + rng.normal(0.0, noise, len(x))


def _qc(fr, sp=None, multi=None, th=None):
    return evaluate_fit(fr, assess(fr), spectrum=sp, multi=multi, thresholds=th)


def _item(rep, key):
    return next(i for i in rep.items if i.key == key)


def _sp(y, x=X):
    return parse_two_column("\n".join(f"{a},{b}" for a, b in zip(x, y)))


# ---------------------------------------------------------------- known truth, normal and noisy data
def test_known_truth_recovered_and_all_required_items_pass():
    y = _spectrum()
    sp = _sp(y)
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", endpoint_avg=5, spectrum_core_level="C 1s")
    frac = fr.components.set_index("component")["area_fraction"]
    assert frac["A"] == pytest.approx(0.75, abs=0.01)                # true fraction 6000 / 8000
    ms = multistart(sp.be, sp.intensity, _comps(), background="linear", endpoint_avg=5, spectrum_core_level="C 1s")
    rep = _qc(fr, sp, ms)
    assert rep.overall == "PASS", rep.frame()[["key", "status", "reason"]]
    assert all(i.status == "PASS" for i in rep.items if i.required)
    assert ms.component_span.max() < 0.01 and ms.n_equivalent >= 2


def test_required_item_not_evaluated_blocks_pass():
    sp = _sp(_spectrum())
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", spectrum_core_level="C 1s")
    rep = _qc(fr, sp)                                                  # initial-value check not run
    assert _item(rep, "initial_value_dependence").status == "NOT EVALUATED"
    assert rep.overall == "NOT EVALUATED"


def test_noisy_data_still_converges_and_is_judged_on_its_own_items():
    sp = _sp(_spectrum(noise=400.0, seed=3))
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", spectrum_core_level="C 1s")
    rep = _qc(fr, sp)
    assert _item(rep, "convergence").status == "PASS"
    assert _item(rep, "residual_runs").status in ("PASS", "CAUTION")  # white noise: no systematic structure
    assert rep.overall != "PASS"


# ---------------------------------------------------------------- systematic misfit (missing component)
def test_missing_component_is_a_warning_even_with_high_r2():
    y = _spectrum(areas=(6000.0, 2000.0)) + component_curve(X, _comps()[0], 286.3, 1.2, 0.3, 2500.0)   # extra peak
    sp = _sp(y)
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", spectrum_core_level="C 1s")
    rep = _qc(fr, sp)
    assert fr.metrics["success"] and fr.metrics["R2"] > 0.8            # converged with a respectable R2 ...
    assert _item(rep, "residual_runs").status == "WARNING"             # ... but the residuals are systematic
    assert rep.overall == "WARNING"


def test_runs_test_values():
    z, runs, n1, n2 = runs_test(np.tile([1.0, -1.0], 30))              # alternating: too many runs
    assert z > 3 and runs == 60
    z, runs, *_ = runs_test(np.r_[np.ones(30), -np.ones(30)])          # two blocks: too few runs
    assert z < -3 and runs == 2
    assert runs_test(np.r_[np.ones(30), -np.ones(3)])[0] is None       # < 10 of one sign: not evaluated


# ---------------------------------------------------------------- too few points / bad start / non-convergence
def test_too_few_points_per_parameter():
    x = np.round(np.linspace(281.0, 292.0, 22), 3)
    y = _spectrum(x=x)
    six = [dataclasses.replace(c, name=f"{c.name}{i}") for i in range(3) for c in _comps()]
    fr = fit_core_level(x, y, six, background="linear")                 # 6 components, 24 parameters, 22 points
    assert _item(_qc(fr), "points_per_parameter").status == "FAIL"
    fr = fit_core_level(x, y, _comps() + [dataclasses.replace(_comps()[0], name="C")], background="linear")   # 12 params
    assert _item(_qc(fr), "points_per_parameter").status == "WARNING"


def test_component_outside_measured_range_is_flagged():
    sp = _sp(_spectrum())
    bad = _comps() + [FitComponent("Z", "C 1s", "single", 298.0, (297.0, 299.0), 1.0, (0.6, 2.0), "other", "test", interpretation="artificial test component")]
    fr = fit_core_level(sp.be, sp.intensity, bad, background="linear", spectrum_core_level="C 1s")
    assert _item(_qc(fr, sp), "components_in_range").status == "WARNING"


def test_bad_start_values_detected_by_multistart():
    sp = _sp(_spectrum())
    far = [dataclasses.replace(c, center=c.bounds[1], fwhm=c.fwhm_bounds[1]) for c in _comps()]
    fr = fit_core_level(sp.be, sp.intensity, far, background="linear", spectrum_core_level="C 1s", max_nfev=4)
    ms = multistart(sp.be, sp.intensity, far, background="linear", spectrum_core_level="C 1s", max_nfev=4)
    rep = _qc(fr, sp, ms)
    assert rep.overall in ("FAIL", "WARNING")


def test_non_convergence_is_fail_and_reported():
    sp = _sp(_spectrum())
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", spectrum_core_level="C 1s", max_nfev=2)
    rep = _qc(fr, sp)
    assert not fr.metrics["success"]
    assert _item(rep, "convergence").status == "FAIL" and rep.overall == "FAIL"
    assert any("did not converge" in d for d in fr.diagnostics)


# ---------------------------------------------------------------- background edge cases (no silent switch)
def test_shirley_fallback_and_inverted_step_are_reported():
    flat = 1000.0 - 50.0 * np.sin(np.pi * (X - X[0]) / (X[-1] - X[0]))  # a dip: nothing above the end-point line
    bg, info = shirley_background_info(X, flat)
    assert info["fallback"] and np.array_equal(bg, shirley_background(X, flat))
    fr = fit_core_level(X, flat, _comps(), background="shirley")
    assert _item(_qc(fr), "background").status == "WARNING"
    assert any("fell back to a linear background" in d for d in fr.diagnostics)
    inv = _spectrum(step=(1600.0, 1000.0))                             # low-BE end higher than high-BE end
    fr = fit_core_level(X, inv, _comps(), background="shirley")
    assert fr.metrics["background_info"]["inverted_step"]
    assert _item(_qc(fr), "background").status in ("CAUTION", "WARNING")


def test_constant_signal_does_not_crash():
    y = np.full(len(X), 1000.0)
    fr = fit_core_level(X, y, _comps(), background="linear")
    rep = _qc(fr)
    assert np.isnan(fr.metrics["R2"])                                  # SST = 0: R2 undefined, not a number
    assert rep.overall in ("FAIL", "WARNING", "NOT EVALUATED")


# ---------------------------------------------------------------- missing values / outliers / duplicates in the input
def _multi_text(n_bad_line=None, bad="NaN"):
    lines = ["Full", " ", "C1s", "1"] + [f"{x:.4f},{v:.4f}" for x, v in zip(X[::-1], _spectrum()[::-1])] + \
            ["", "Full", " ", "O1s", "1"] + [f"{x + 250:.4f},{v:.4f}" for x, v in zip(X[::-1], _spectrum(seed=2)[::-1])]
    if n_bad_line is not None:
        x0 = lines[n_bad_line].split(",")[0]
        lines[n_bad_line] = f"{x0},{bad}" if bad != "" else f"{x0},"
    return "\n".join(lines), lines


@pytest.mark.parametrize("bad", ["NaN", "", "abc"])
def test_missing_value_row_keeps_the_region_and_reports_the_line(bad):
    text, lines = _multi_text(50, bad)
    regs = {r.region: r for r in parse_phi_multiregion(text)}
    assert set(regs) == {"C1s", "O1s"}                                 # previously the region was cut in two
    c = regs["C1s"]
    assert len(c.be) == len(X) - 1 and c.n_dropped == 1 and c.dropped_lines == [51]
    assert any("line(s) 51" in n for n in c.notes)
    fr = fit_core_level(c.be, c.intensity, _comps(), background="linear", spectrum_core_level="C 1s")
    assert _item(_qc(fr, c), "input_data").status == "CAUTION"


def test_outlier_is_not_removed():
    y = _spectrum()
    y[80] += 5000.0                                                     # single spike
    sp = _sp(y)
    assert len(sp.be) == len(X) and sp.n_dropped == 0                   # data kept as measured
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", spectrum_core_level="C 1s")
    assert fr.metrics["n_points"] == len(X)


def test_duplicate_be_is_a_warning():
    y = _spectrum()
    x = X.copy(); x[10] = x[11]
    sp = parse_two_column("\n".join(f"{a},{b}" for a, b in zip(x, y)))
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", spectrum_core_level="C 1s")
    assert _item(_qc(fr, sp), "input_data").status == "WARNING"


def test_duplicate_quantification_rows_are_refused_but_provider_labels_can_be_summed():
    t = pd.DataFrame([dict(sample="S", core_level="C 1s", component="C_Ti", area=10.0, role="framework_C"),
                      dict(sample="S", core_level="Ti 2p", component="Ti_lowBE", area=20.0, role="framework_metal"),
                      dict(sample="S", core_level="Ti 2p", component="Ti_lowBE", area=20.0, role="framework_metal")])
    with pytest.raises(ValueError, match="duplicate component row"):
        quantify_sample(t, {"C 1s": 1.0, "Ti 2p": 1.0}, QuantOptions(m_target=3, x_target=2))
    q = quantify_sample(t, {"C 1s": 1.0, "Ti 2p": 1.0}, QuantOptions(m_target=3, x_target=2, duplicate_components="sum"))
    assert any("summed" in w for w in q.warnings)


# ---------------------------------------------------------------- reproducibility and processing record
def test_multistart_is_reproducible_with_a_seed():
    sp = _sp(_spectrum())
    a = multistart(sp.be, sp.intensity, _comps(), n_starts=5, seed=7, background="linear")
    b = multistart(sp.be, sp.intensity, _comps(), n_starts=5, seed=7, background="linear")
    pd.testing.assert_frame_equal(a.table, b.table)
    assert a.settings["seed"] == 7 and len(a.table) == 6


def test_processing_record_lists_what_was_done():
    text, _ = _multi_text(50)
    c = parse_phi_multiregion(text)[0]
    c.source_name = "artificial_multi.csv"
    fr = fit_core_level(c.be, c.intensity, _comps(), background="shirley", spectrum_core_level="C 1s")
    tr = trace(fr, c, _comps(), {"background": "shirley"})
    assert tr["input"]["file"] == "artificial_multi.csv" and tr["input"]["ignored_file_lines"] == [51]
    assert tr["input"]["points_read"] == len(X) and tr["points_used_in_fit"] == len(X) - 1
    assert tr["background"]["method_used"] in ("shirley", "linear", "shirley (not converged)")
    assert tr["optimizer"]["function"] == "scipy.optimize.least_squares" and tr["function_evaluations"] > 0
    assert tr["points_below_background_set_to_zero"] >= 0 and len(tr["model"]) == 2


def test_report_counts_detect_unread_blocks():
    txt = "Curve Fit Summary\nfoo\nCurve Fit Summary\nAtomic Concentration Table\n"
    bands = pd.DataFrame({"summary_index": [0, 0]})
    c = ds.report_parse_counts(txt.encode(), "r.txt", bands, pd.DataFrame())
    assert c["curve_fit_summaries_found"] == 2 and c["curve_fit_summaries_read"] == 1 and not c["complete"]


def test_qc_does_not_change_the_fit():
    sp = _sp(_spectrum())
    fr = fit_core_level(sp.be, sp.intensity, _comps(), background="shirley", spectrum_core_level="C 1s")
    before = fr.components.copy()
    _qc(fr, sp, multistart(sp.be, sp.intensity, _comps(), n_starts=3, spectrum_core_level="C 1s"))
    pd.testing.assert_frame_equal(before, fr.components)
    assert QC_DEFAULTS["multistart_span_caution"] == 0.05 and QC_DEFAULTS["multistart_span_warning"] == 0.10


def test_runs_test_false_alarm_rate_with_correct_model_is_low_at_the_default_thresholds():
    """Basis of the provisional runs-test defaults: correct model, white noise, 5-point end averaging."""
    zs = []
    for seed in range(60):
        sp = _sp(_spectrum(seed=100 + seed))
        fr = fit_core_level(sp.be, sp.intensity, _comps(), background="linear", endpoint_avg=5)
        zs.append(abs(runs_test(fr.curves["residual"].to_numpy())[0]))
    zs = np.array(zs)
    assert np.mean(zs > QC_DEFAULTS["runs_z_warning"]) <= 0.02
    assert np.mean(zs > QC_DEFAULTS["runs_z_caution"]) <= 0.25
