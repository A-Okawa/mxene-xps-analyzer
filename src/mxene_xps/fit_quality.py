"""Analysis-quality (QC) evaluation of one Python fit: individual items -> overall status.

Statuses
  PASS           the item meets its criterion
  CAUTION        minor issue; the result can be used with the stated caveat
  WARNING        check or re-analyse before using the result
  FAIL           the analysis failed or the item does not meet its criterion
  NOT EVALUATED  the item could not be (or has not yet been) evaluated

Overall status = the worst *required* item (FAIL > WARNING > NOT EVALUATED > CAUTION > PASS).  A good item never
offsets a bad one, and a required item that was not evaluated keeps the overall status from being PASS.
Reference items (R^2, residual/noise ratio, residual autocorrelation, clipped points) are displayed with their
values but are never judged: no established criterion exists for this data type.

"Fit converged" (optimizer termination) and "scientifically acceptable" are separate items; convergence alone never
gives PASS.  Thresholds marked *provisional* are software defaults (editable), not physical constants.
Nothing here changes a fit result.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .calibration import IDENT_THRESHOLDS
from .fitting import fit_core_level
from .models import FitComponent

LEVELS = ("PASS", "CAUTION", "WARNING", "FAIL", "NOT EVALUATED")
_RANK = {"PASS": 0, "CAUTION": 1, "NOT EVALUATED": 2, "WARNING": 3, "FAIL": 4}

QC_DEFAULTS = {
    # Provisional: |z| of the residual runs test.  Set from a simulation of this app's own processing (correct peak
    # model, white noise, linear end-point background; 200 spectra per case, tests/test_fit_quality.py): with
    # single-point end points the background itself is noisy and |z| > 3 occurs in up to ~30 % and |z| > 5 in up
    # to ~9 % of correctly modelled spectra; with 5-point end averaging, |z| > 3 in <= 13 % and |z| > 5 in <= 0.5 %.
    "runs_z_caution": 3.0,
    "runs_z_warning": 5.0,
    "runs_min_per_sign": 10,               # normal approximation of the runs test needs >= 10 of each sign
    "points_per_param_warning": 2.0,       # provisional
    "multistart_span_caution": IDENT_THRESHOLDS["alt_span_weak"],   # existing app rule (0.05)
    "multistart_span_warning": IDENT_THRESHOLDS["alt_span_non"],    # existing app rule (0.10)
    "multistart_delta_aic": 2.0,           # fits within dAIC < 2 of the best are treated as equivalent
    "n_starts": 10,
    "seed": 0,
}
BASIS = {
    "definition": "by definition",
    "existing": "existing app rule",
    "provisional": "provisional default (editable)",
    "statistical": "statistical test; thresholds provisional (editable)",
    "reference": "reference value only (no established criterion)",
}


@dataclass
class QCItem:
    key: str
    label: str
    required: bool
    status: str
    value: str
    criterion: str
    reason: str
    basis: str
    what_to_check: str = ""


@dataclass
class QCReport:
    items: list[QCItem]
    overall: str
    overall_reason: str
    thresholds: dict = field(default_factory=dict)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([dataclasses.asdict(i) for i in self.items])

    def to_dict(self) -> dict:
        return {"overall": self.overall, "overall_reason": self.overall_reason, "thresholds": self.thresholds,
                "items": [dataclasses.asdict(i) for i in self.items],
                "note": ("Overall = worst required item; reference items are not judged. 'Converged' is not the same as "
                         "'scientifically acceptable'.")}


# ------------------------------------------------------------------------------------------------- statistics
def runs_test(residual: np.ndarray, min_per_sign: int = 10) -> tuple[Optional[float], int, int, int]:
    """Wald-Wolfowitz runs test on the residual signs (zeros dropped).  Returns (z, runs, n_pos, n_neg); z is None
    when either sign has fewer than ``min_per_sign`` points (normal approximation not valid)."""
    r = np.asarray(residual, float)
    r = r[np.isfinite(r) & (r != 0)]
    s = r > 0
    n1, n2 = int(s.sum()), int((~s).sum())
    runs = int(1 + np.sum(s[1:] != s[:-1])) if len(s) else 0
    if n1 < min_per_sign or n2 < min_per_sign:
        return None, runs, n1, n2
    n = n1 + n2
    mu = 2.0 * n1 * n2 / n + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n * n * (n - 1.0))
    return (float((runs - mu) / np.sqrt(var)) if var > 0 else None), runs, n1, n2


def noise_sigma(y: np.ndarray) -> float:
    """Robust white-noise estimate from second differences (MAD / sqrt(6)); reference only."""
    d = np.diff(np.asarray(y, float), 2)
    if len(d) < 5:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(6.0))


def lag1_autocorrelation(r: np.ndarray) -> float:
    r = np.asarray(r, float) - np.mean(r)
    den = float(np.sum(r * r))
    return float(np.sum(r[1:] * r[:-1]) / den) if den > 0 else float("nan")


# ------------------------------------------------------------------------------------------------- multi-start
@dataclass
class MultiStartResult:
    table: pd.DataFrame            # one row per start (start 0 = knowledge-base start values)
    component_span: pd.Series      # max-min area fraction over equivalent fits
    role_span: pd.Series
    n_equivalent: int
    nominal_delta_aic: float       # nominal (KB-start) fit vs the best start
    settings: dict


def multistart(be, intensity, components: list[FitComponent], n_starts: int = QC_DEFAULTS["n_starts"],
               seed: int = QC_DEFAULTS["seed"], background: str = "shirley", endpoint_avg: int = 1,
               spectrum_core_level: Optional[str] = None, delta_aic: float = QC_DEFAULTS["multistart_delta_aic"],
               **fit_kw) -> MultiStartResult:
    """Refit from ``n_starts`` random start points (centre and FWHM uniform inside each component's window,
    reproducible with ``seed``) plus the knowledge-base start.  Models, windows and constraints are unchanged.
    Fits with n*ln(SSE/SSE_min) < delta_aic are treated as equivalent; the spread of their area fractions shows how
    far the decomposition depends on the start values."""
    rng = np.random.default_rng(seed)
    starts = [list(components)]
    for _ in range(int(n_starts)):
        starts.append([dataclasses.replace(c, center=float(rng.uniform(*c.bounds)), fwhm=float(rng.uniform(*c.fwhm_bounds)))
                       for c in components])
    rows, fracs, roles = [], [], []
    names = [c.name for c in components]
    for i, comps in enumerate(starts):
        try:
            fr = fit_core_level(be, intensity, comps, background=background, endpoint_avg=endpoint_avg,
                                spectrum_core_level=spectrum_core_level, **fit_kw)
            n = fr.metrics["n_points"]
            sse = float(fr.metrics["RMSE"]) ** 2 * n
            f = fr.components.set_index("component")["area_fraction"].reindex(names)
            rl = fr.components.groupby("role")["area_fraction"].sum()
            rows.append({"start": i, "start_values": "knowledge base" if i == 0 else f"random (seed {seed})",
                         "converged": bool(fr.metrics["success"]), "RMSE": fr.metrics["RMSE"], "SSE": sse, "n": n, "error": ""})
            fracs.append(f.to_numpy())
            roles.append(rl)
        except Exception as e:  # noqa: BLE001  a failed start is recorded, never replaced by a value
            rows.append({"start": i, "start_values": "knowledge base" if i == 0 else f"random (seed {seed})",
                         "converged": False, "RMSE": np.nan, "SSE": np.nan, "n": np.nan, "error": str(e)})
            fracs.append(np.full(len(names), np.nan))
            roles.append(pd.Series(dtype=float))
    t = pd.DataFrame(rows)
    ok = t["converged"] & t["SSE"].notna() & (t["SSE"] > 0)
    fr_df = pd.DataFrame(fracs, columns=names)
    role_df = pd.DataFrame(roles).reset_index(drop=True)
    if ok.any():
        best = float(t.loc[ok, "SSE"].min())
        t["delta_AIC_vs_best"] = np.where(ok, t["n"] * np.log(t["SSE"] / best), np.nan)
        t["equivalent"] = ok & (t["delta_AIC_vs_best"] < delta_aic)
    else:
        t["delta_AIC_vs_best"] = np.nan
        t["equivalent"] = False
    t = pd.concat([t, fr_df.add_prefix("fraction: ")], axis=1)
    eq = t["equivalent"].to_numpy(bool)
    comp_span = (fr_df[eq].max() - fr_df[eq].min()) if eq.sum() >= 2 else pd.Series(np.nan, index=names)
    role_span = (role_df[eq].max() - role_df[eq].min()) if eq.sum() >= 2 else pd.Series(dtype=float)
    nominal_daic = float(t.loc[0, "delta_AIC_vs_best"]) if ok.iloc[0] else float("nan")
    return MultiStartResult(table=t, component_span=comp_span, role_span=role_span, n_equivalent=int(eq.sum()),
                            nominal_delta_aic=nominal_daic,
                            settings={"n_starts": int(n_starts), "seed": int(seed), "background": background,
                                      "endpoint_avg": int(endpoint_avg), "delta_aic_equivalence": delta_aic,
                                      "sampling": "centre and FWHM uniform within each KB window; eta 0.35; areas by NNLS"})


# ------------------------------------------------------------------------------------------------- evaluation
def _fmt(v, f="{:.3g}"):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def evaluate_fit(fr, ident: Optional[pd.DataFrame] = None, spectrum=None, multi: Optional[MultiStartResult] = None,
                 thresholds: Optional[dict] = None) -> QCReport:
    th = {**QC_DEFAULTS, **(thresholds or {})}
    m = fr.metrics
    items: list[QCItem] = []
    add = items.append

    # 1 optimizer convergence (program-level success; never sufficient on its own)
    ok = bool(m.get("success"))
    add(QCItem("convergence", "Optimizer convergence", True, "PASS" if ok else "FAIL",
               f"status {m.get('status', '—')}, {m.get('nfev', '—')} evaluations", "termination condition met",
               "converged (says nothing about whether the model is adequate)" if ok else
               f"did not converge: {m.get('message', '')}", BASIS["definition"],
               "" if ok else "Do not use the parameters; change the model window or start values and refit."))

    # 2 data points per free parameter
    n, k = int(m.get("n_points", 0)), int(m.get("n_params", 0))
    ratio = n / k if k else float("nan")
    if k and n <= k:
        st, why = "FAIL", f"{n} points for {k} free parameters: the fit is undetermined"
    elif k and ratio < th["points_per_param_warning"]:
        st, why = "WARNING", f"fewer data points per free parameter than {th['points_per_param_warning']:g} ({ratio:.2f})"
    else:
        st, why = "PASS", f"{ratio:.1f} points per free parameter"
    add(QCItem("points_per_parameter", "Data points per free parameter", True, st, f"{n} / {k}",
               f"> {th['points_per_param_warning']:g} (n > k required)", why, BASIS["provisional"],
               "Measure a wider window or a finer step, or reduce the number of components." if st != "PASS" else ""))

    # 3 residual runs test (systematic misfit)
    res = fr.curves["residual"].to_numpy()
    z, runs, n1, n2 = runs_test(res, int(th["runs_min_per_sign"]))
    if z is None:
        st, why = "NOT EVALUATED", f"too few residuals of one sign ({n1} positive, {n2} negative)"
    elif abs(z) > th["runs_z_warning"]:
        st, why = "WARNING", (f"residual runs test z = {z:+.1f}: " + ("residuals are systematically clustered; the model "
                              "(peaks or background) does not describe the spectrum shape" if z < 0 else
                              "residual signs alternate too often"))
    elif abs(z) > th["runs_z_caution"]:
        st, why = "CAUTION", (f"residual runs test z = {z:+.1f}: some systematic structure; with single-point background "
                              "end points this can come from the noisy background alone")
    else:
        st, why = "PASS", f"residual runs test z = {z:+.1f}: no systematic structure detected"
    add(QCItem("residual_runs", "Residual randomness (runs test)", True, st, f"z = {_fmt(z, '{:+.2f}')} ({runs} runs)",
               f"|z| ≤ {th['runs_z_caution']:g} PASS, ≤ {th['runs_z_warning']:g} CAUTION, else WARNING", why,
               BASIS["statistical"],
               "Look at the residual plot; a missing component, a line-shape limitation (e.g. asymmetric metallic "
               "peaks) or the background can cause this. The component areas are not reliable." if st == "WARNING" else
               "Look at the residual plot; try averaging more background end points (e.g. 5)." if st == "CAUTION" else ""))

    # 4 background as actually computed
    bi = m.get("background_info") or {}
    if not bi:
        st, why, val = "NOT EVALUATED", "background details were not recorded for this fit", str(m.get("background"))
    elif bi.get("method") == "linear":
        st, why, val = "PASS", "linear background, as selected", "linear"
    elif bi.get("fallback"):
        st, why, val = "WARNING", f"Shirley fell back to a linear background ({bi['fallback']})", "linear (fallback)"
    elif not bi.get("converged"):
        st, why, val = "WARNING", f"Shirley did not converge in {bi.get('max_iter')} iterations", "shirley (not converged)"
    elif bi.get("inverted_step"):
        st, why, val = "CAUTION", "inverted step: low-BE end more intense than the high-BE end", f"shirley, {bi.get('iterations')} it."
    else:
        st, why, val = "PASS", f"Shirley converged in {bi.get('iterations')} iterations", f"shirley, {bi.get('iterations')} it."
    add(QCItem("background", "Background (as computed)", True, st, val, "converged, no fallback, normal step direction",
               why, BASIS["definition"], "Check the end points and the window." if st != "PASS" else ""))

    # 5 parameters at a window edge (BE, FWHM)
    comp = fr.components
    edge = [f"{r.component} ({r.at_bound})" for r in comp.itertuples() if r.at_bound]
    add(QCItem("parameter_bounds", "BE / FWHM at a window edge", True, "WARNING" if edge else "PASS",
               ", ".join(edge) or "none", "no BE or FWHM on the edge of its knowledge-base window",
               "parameter(s) pushed to the edge: the window or the component set may not fit this spectrum" if edge
               else "all BE and FWHM inside their windows", BASIS["existing"],
               "Do not report these values as fitted; check the model window." if edge else ""))

    # 6 components whose start lies outside the measured range
    outside = [d.split(":")[0] for d in fr.diagnostics if "outside the measured BE range" in d]
    add(QCItem("components_in_range", "Components inside the measured range", True, "WARNING" if outside else "PASS",
               ", ".join(outside) or "all", "every component start within the measured BE range",
               "component(s) not constrained by data" if outside else "all components lie in the measured range",
               BASIS["existing"], "Measure a wider window or remove these components." if outside else ""))

    # 7 identifiability (covariance-based)
    cov_failed = any("covariance could not be estimated" in d.lower() for d in fr.diagnostics)
    if ident is None or not len(ident) or cov_failed:
        st, val, why = "NOT EVALUATED", "—", "parameter covariance not available"
    else:
        cnt = ident["status"].value_counts()
        val = ", ".join(f"{k}: {v}" for k, v in cnt.items())
        non = list(ident.loc[ident["status"] == "non-identifiable", "component"])
        weak = list(ident.loc[ident["status"].isin(["weakly identifiable", "boundary-limited"]), "component"])
        if non:
            st, why = "WARNING", "individual areas not uniquely determined: " + ", ".join(non) + "; use role-grouped totals"
        elif weak:
            st, why = "CAUTION", "weakly identifiable or boundary-limited: " + ", ".join(weak)
        else:
            st, why = "PASS", "all components identifiable within this model"
    add(QCItem("identifiability", "Component identifiability", True, st, val,
               "existing identifiability thresholds (standard error, |r|, area fraction)", why, BASIS["existing"],
               "Report role-grouped sums rather than these individual components." if st == "WARNING" else ""))

    # 8 initial-value dependence (multi-start)
    if multi is None:
        add(QCItem("initial_value_dependence", "Initial-value dependence", True, "NOT EVALUATED", "not run",
                   f"area-fraction span over equivalent fits ≤ {th['multistart_span_caution']:g}",
                   "not evaluated yet (run the multi-start check)", BASIS["existing"],
                   "Run the initial-value check before reporting component fractions."))
    else:
        span = multi.component_span.dropna()
        mx = float(span.max()) if len(span) else float("nan")
        worst = span.idxmax() if len(span) else "—"
        if multi.n_equivalent < 2:
            st, why = "NOT EVALUATED", f"fewer than two equivalent converged fits ({multi.n_equivalent})"
        elif np.isfinite(multi.nominal_delta_aic) and multi.nominal_delta_aic >= th["multistart_delta_aic"]:
            st, why = "WARNING", (f"a better local minimum exists (reported fit is ΔAIC = {multi.nominal_delta_aic:.1f} "
                                  "above the best start)")
        elif mx >= th["multistart_span_warning"]:
            st, why = "WARNING", f"initial-value dependence: area fraction of {worst} varies by {mx:.3f} among equivalent fits"
        elif mx >= th["multistart_span_caution"]:
            st, why = "CAUTION", f"initial-value dependence: area fraction of {worst} varies by {mx:.3f} among equivalent fits"
        else:
            st, why = "PASS", f"area fractions stable within {mx:.3f} among {multi.n_equivalent} equivalent fits"
        add(QCItem("initial_value_dependence", "Initial-value dependence", True, st,
                   f"max span {_fmt(mx, '{:.3f}')} ({multi.n_equivalent}/{len(multi.table)} equivalent)",
                   f"span ≤ {th['multistart_span_caution']:g} PASS, ≤ {th['multistart_span_warning']:g} CAUTION; "
                   f"equivalent = ΔAIC < {th['multistart_delta_aic']:g}", why, BASIS["existing"],
                   "Individual fractions depend on the start values; report role-grouped totals." if st == "WARNING" else ""))

    # 9 input data
    if spectrum is None:
        add(QCItem("input_data", "Input data", True, "NOT EVALUATED", "—", "no missing rows, no duplicate BE",
                   "import record not available for this fit", BASIS["definition"]))
    else:
        probs, st = [], "PASS"
        if getattr(spectrum, "n_dropped", 0):
            lines = getattr(spectrum, "dropped_lines", []) or []
            probs.append(f"{spectrum.n_dropped} missing/invalid row(s) ignored" + (f" (file lines {', '.join(map(str, lines[:10]))})" if lines else ""))
            st = "CAUTION"
        if len(np.unique(spectrum.be)) != len(spectrum.be):
            probs.append("duplicate BE values")
            st = "WARNING"
        if getattr(spectrum, "n_segments", 1) > 1:
            probs.append(f"{spectrum.n_segments} BE segments (discontinuities)")
            st = "WARNING"
        if any("unusually wide" in d for d in fr.diagnostics):
            probs.append("unusually wide BE span")
            st = st if st == "WARNING" else "CAUTION"
        add(QCItem("input_data", "Input data", True, st, f"{len(spectrum.be)} points used",
                   "no missing rows, no duplicate BE, one continuous region", "; ".join(probs) or "no problems found",
                   BASIS["definition"], "Check the export at the listed lines." if probs else ""))

    # reference values (never judged)
    y = fr.curves["observed"].to_numpy()
    sig = noise_sigma(y)
    rmse = float(m.get("RMSE", np.nan))
    for key, label, val in (
            ("ref_R2", "R² (reference)", _fmt(m.get("R2"), "{:.4f}")),
            ("ref_rmse_noise", "RMSE / estimated noise (reference)", _fmt(rmse / sig if sig and np.isfinite(sig) and sig > 0 else None, "{:.2f}")),
            ("ref_lag1", "Residual lag-1 autocorrelation (reference)", _fmt(lag1_autocorrelation(res), "{:+.2f}")),
            ("ref_clipped", "Points below background set to 0 (reference)", f"{m.get('n_negative_clipped', '—')} / {n}")):
        add(QCItem(key, label, False, "NOT EVALUATED", val, "no established criterion for this data type",
                   "shown for information; not used in the overall status", BASIS["reference"]))

    req = [i for i in items if i.required]
    overall = max((i.status for i in req), key=lambda s: _RANK[s]) if req else "NOT EVALUATED"
    worst = [i.label for i in req if i.status == overall]
    reason = ("all required items pass" if overall == "PASS" else f"{overall}: " + ", ".join(worst))
    return QCReport(items=items, overall=overall, overall_reason=reason, thresholds=th)


def trace(fr, spectrum=None, components: Optional[list[FitComponent]] = None, settings: Optional[dict] = None) -> dict:
    """Processing record of one fit (what was read, what was done to it, with which model and optimizer)."""
    m = fr.metrics
    sp = spectrum
    out = {
        "input": None if sp is None else {
            "file": getattr(sp, "source_name", None), "sha256": getattr(sp, "source_sha256", None),
            "region": getattr(sp, "region", None), "core_level": getattr(sp, "core_level", None),
            "points_read": int(len(sp.be)) + int(getattr(sp, "n_dropped", 0)), "points_imported": int(len(sp.be)),
            "rows_ignored": int(getattr(sp, "n_dropped", 0)), "ignored_file_lines": list(getattr(sp, "dropped_lines", []) or []),
            "sorted_to_ascending_BE": bool(getattr(sp, "was_descending", False)), "import_notes": list(getattr(sp, "notes", []) or [])},
        "points_used_in_fit": m.get("n_points"),
        "fit_BE_range_eV": m.get("BE_range"),
        "processing_order": ["drop non-finite rows", "sort by BE", "background (" + str((m.get("background_info") or {}).get("method_used", m.get("background"))) + ")",
                             "subtract background; values below 0 set to 0 for the fit", "NNLS start areas",
                             "bounded least squares (pseudo-Voigt; doublets share FWHM and eta; KB split and ratio)"],
        "background": m.get("background_info"),
        "points_below_background_set_to_zero": m.get("n_negative_clipped"),
        "optimizer": m.get("optimizer"), "optimizer_status": m.get("status"), "optimizer_message": m.get("message"),
        "function_evaluations": m.get("nfev"),
        "model": None if components is None else [
            {"name": c.name, "kind": c.kind, "role": c.role, "start_BE": c.center, "BE_window": list(c.bounds),
             "start_FWHM": c.fwhm, "FWHM_window": list(c.fwhm_bounds), "split": c.split,
             "ratio_primary_secondary": c.ratio_primary_secondary, "source": c.source} for c in components],
        "settings": settings or {},
        "line_shape": "pseudo-Voigt (unit area), eta shared within a doublet",
        "random_seed": None,
    }
    return out
