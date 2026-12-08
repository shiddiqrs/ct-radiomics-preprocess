"""Intraclass correlation coefficients (Shrout & Fleiss 1979; McGraw & Wong 1996).

``Y`` is an (n subjects x k measurements) array. Here subjects are patients
and measurements are perturbed versions of the same image/mask, so each
column is one perturbation.

Forms, in Shrout & Fleiss notation:

* ``"1,1"``: one-way random effects, single measurement. This is what
  Zwanenburg et al. (2019) used for perturbation robustness, because the
  perturbations applied to one patient are not the "same rater" as the
  perturbations applied to another.
* ``"2,1"``: two-way random effects, absolute agreement, single measurement.
* ``"3,1"``: two-way mixed effects, consistency, single measurement.

Confidence intervals use the F-distribution formulas from McGraw & Wong (1996).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import f as fdist

FORMS = ("1,1", "2,1", "3,1")


def _anova(Y: np.ndarray):
    n, k = Y.shape
    grand = Y.mean()
    ss_total = ((Y - grand) ** 2).sum()
    ss_rows = k * ((Y.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((Y.mean(axis=0) - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    msw = (ss_total - ss_rows) / (n * (k - 1))
    return n, k, msr, msc, mse, msw


def icc(Y, form: str = "1,1", alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (icc, lower, upper) for the requested form. NaN if undefined
    (fewer than 2 subjects or measurements, non-finite values, or no
    variance at all)."""
    Y = np.asarray(Y, dtype=float)
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    if Y.ndim != 2 or Y.shape[0] < 2 or Y.shape[1] < 2 or not np.all(np.isfinite(Y)):
        return (np.nan, np.nan, np.nan)
    n, k, msr, msc, mse, msw = _anova(Y)
    q = 1 - alpha / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        if form == "1,1":
            if msr + (k - 1) * msw == 0:
                return (np.nan, np.nan, np.nan)
            r = (msr - msw) / (msr + (k - 1) * msw)
            f0 = msr / msw
            fl = f0 / fdist.ppf(q, n - 1, n * (k - 1))
            fu = f0 * fdist.ppf(q, n * (k - 1), n - 1)
            lo, hi = (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1)
        elif form == "3,1":
            if msr + (k - 1) * mse == 0:
                return (np.nan, np.nan, np.nan)
            r = (msr - mse) / (msr + (k - 1) * mse)
            f0 = msr / mse
            fl = f0 / fdist.ppf(q, n - 1, (n - 1) * (k - 1))
            fu = f0 * fdist.ppf(q, (n - 1) * (k - 1), n - 1)
            lo, hi = (fl - 1) / (fl + k - 1), (fu - 1) / (fu + k - 1)
        else:  # 2,1
            denom = msr + (k - 1) * mse + k * (msc - mse) / n
            if denom == 0:
                return (np.nan, np.nan, np.nan)
            r = (msr - mse) / denom
            a = k * r / (n * (1 - r))
            b = 1 + k * r * (n - 1) / (n * (1 - r))
            v = (a * msc + b * mse) ** 2 / ((a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1)))
            fl = fdist.ppf(q, n - 1, v)
            fu = fdist.ppf(q, v, n - 1)
            lo = n * (msr - fl * mse) / (fl * (k * msc + (k * n - k - n) * mse) + n * msr)
            hi = n * (fu * msr - mse) / (k * msc + (k * n - k - n) * mse + n * fu * msr)
    return (float(r), float(lo), float(hi))


# Koo & Li (2016): poor < 0.5, moderate 0.5-0.75, good 0.75-0.9, excellent > 0.9
KOO_LI = ((0.9, "excellent"), (0.75, "good"), (0.5, "moderate"), (-np.inf, "poor"))


def koo_li_category(value: float) -> str:
    if not np.isfinite(value):
        return "undefined"
    for cut, name in KOO_LI:
        if value >= cut:
            return name
    return "poor"
