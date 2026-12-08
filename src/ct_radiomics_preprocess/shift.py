"""Acquisition-shift probe.

If a classifier can tell which cohort (site, scanner, protocol) a feature
vector came from, the features carry information about acquisition as well
as about the patient. This module fits a plain cross-validated logistic
regression to predict the cohort label, reports the out-of-fold AUC (the
"domain AUC"), a label-permutation p-value, the features that drive the
prediction, and how each feature correlates with voxel spacing or slice
thickness columns when those are supplied.

A domain AUC near 0.5 does not prove that cohorts are interchangeable, and a
high one does not say which features are clinically wrong. It is a check, not
a verdict. With small n the permutation p-value matters more than the AUC.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ShiftResult:
    auc: float
    perm_p: float
    n_perm: int
    fold_aucs: list[float]
    n_samples: int
    n_features: int
    classes: list[str]
    grouped: bool
    roc: tuple[np.ndarray, np.ndarray]
    drivers: pd.DataFrame          # feature, coef, abs_coef, univariate_auc
    spacing_corr: pd.DataFrame     # feature x meta column Spearman rho
    oof: np.ndarray = field(repr=False, default=None)


def _model(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=10000))


def _splitter(y, groups, n_splits, seed):
    if groups is not None:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _oof(X, y, groups, n_splits, seed, C):
    oof = np.full(len(y), np.nan)
    fold_aucs = []
    for tr, te in _splitter(y, groups, n_splits, seed).split(X, y, groups):
        m = _model(C).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        oof[te] = p
        if len(np.unique(y[te])) == 2:
            fold_aucs.append(float(roc_auc_score(y[te], p)))
    return oof, fold_aucs


def _permute(y, groups, rng):
    if groups is None:
        return rng.permutation(y)
    yp = y.copy()
    for g in np.unique(groups):          # shuffle labels inside each group (e.g. patient)
        idx = np.flatnonzero(groups == g)
        yp[idx] = rng.permutation(y[idx])
    return yp


def clean_features(df: pd.DataFrame, exclude: list[str]) -> pd.DataFrame:
    """Numeric, finite, non-constant feature columns."""
    cols = [c for c in df.columns if c not in exclude and not c.startswith(("diagnostics_", "meta_"))]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().all() & np.isfinite(X).all()]
    return X.loc[:, X.std(ddof=0) > 0]


def domain_probe(
    df: pd.DataFrame,
    cohort_col: str,
    group_col: str | None = None,
    meta_cols: list[str] | None = None,
    n_splits: int = 5,
    n_perm: int = 200,
    C: float = 1.0,
    seed: int = 0,
) -> ShiftResult:
    """Cross-validated cohort prediction from features. Two cohorts only.

    ``group_col`` keeps all rows of a group (e.g. the same patient processed
    two ways) in the same fold, and the permutation test then shuffles
    labels within groups.
    """
    meta_cols = [c for c in (meta_cols or []) if c in df.columns]
    classes = sorted(df[cohort_col].astype(str).unique())
    if len(classes) != 2:
        raise ValueError(f"need exactly two cohorts, got {classes}")
    y = (df[cohort_col].astype(str) == classes[1]).to_numpy().astype(int)
    groups = df[group_col].to_numpy() if group_col else None
    exclude = [cohort_col] + ([group_col] if group_col else []) + meta_cols + ["case", "condition", "family", "cohort"]
    Xdf = clean_features(df, exclude)
    X = Xdf.to_numpy()
    n_min = np.bincount(y).min()
    k = int(min(n_splits, n_min, len(np.unique(groups)) if groups is not None else n_min))
    if k < 2:
        raise ValueError("too few samples per cohort for cross-validation")

    oof, fold_aucs = _oof(X, y, groups, k, seed, C)
    auc = float(roc_auc_score(y, oof))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        yp = _permute(y, groups, rng)
        if len(np.unique(yp)) < 2:
            continue
        o, _ = _oof(X, yp, groups, k, seed, C)
        null.append(roc_auc_score(yp, o))
    null = np.array(null)
    perm_p = float((1 + (null >= auc).sum()) / (1 + len(null))) if len(null) else np.nan

    full = _model(C).fit(X, y)
    coef = full[-1].coef_[0]
    uni = np.array([roc_auc_score(y, X[:, j]) for j in range(X.shape[1])])
    drivers = pd.DataFrame({
        "feature": Xdf.columns, "coef": coef, "abs_coef": np.abs(coef),
        "univariate_auc": np.maximum(uni, 1 - uni),
    }).sort_values("abs_coef", ascending=False, ignore_index=True)

    corr = pd.DataFrame({"feature": Xdf.columns})
    for mc in meta_cols:
        v = pd.to_numeric(df[mc], errors="coerce").to_numpy()
        rho = [spearmanr(X[:, j], v).statistic if np.nanstd(v) > 0 else np.nan for j in range(X.shape[1])]
        corr[f"rho_{mc}"] = rho
    fpr, tpr, _ = roc_curve(y, oof)
    return ShiftResult(auc, perm_p, len(null), fold_aucs, len(y), X.shape[1], classes,
                       groups is not None, (fpr, tpr), drivers, corr, oof)
