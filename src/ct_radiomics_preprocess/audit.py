"""``ctprep audit``: perturbation robustness, spacing summary and an
acquisition-shift probe, written up as one self-contained HTML report."""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from . import __version__
from . import spacing as sp
from .dicom_io import read_ct_series, rtstruct_to_mask, seg_to_mask
from .features import extract_from_images
from .icc import icc, koo_li_category
from .perturb import (PerturbConfig, _resample_pair, crop_to_mask, estimate_noise_sigma, perturbations,
                      simulate_thick_slices)
from .shift import ShiftResult, domain_probe

log = logging.getLogger(__name__)

FAMILY_ORDER = ["spacing", "rotation", "translation", "noise", "volume", "contour", "chain"]
META = ["meta_pixel_spacing", "meta_slice_spacing", "meta_mask_voxels", "meta_noise_sigma"]


@dataclass
class AuditConfig:
    perturb: PerturbConfig = field(default_factory=PerturbConfig)
    icc_form: str = "1,1"
    robust_lower_bound: float = 0.90      # Zwanenburg et al. 2019: lower 95% CI >= 0.90
    roi_names: list[str] = field(default_factory=lambda: ["GTV-1"])
    prefer_seg: bool = False
    simulate_thickness_mm: float | None = 6.0
    jobs: int = 1
    n_perm: int = 200


# --------------------------------------------------------------------------- extraction

def _find_cases(root: Path, prefer_seg: bool):
    cases = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / "CT").exists():
            continue
        if (d / "SEG").exists() and (prefer_seg or not (d / "RTSTRUCT").exists()):
            cases.append((d.name, d / "CT", "seg", d / "SEG"))
        elif (d / "RTSTRUCT").exists():
            cases.append((d.name, d / "CT", "rtstruct", d / "RTSTRUCT"))
    return cases


def _case_rows(job):
    case, ct_dir, kind, mpath, cfg, params = job
    t0 = time.time()
    ct = read_ct_series(ct_dir)
    mask = rtstruct_to_mask(mpath, ct, cfg.roi_names) if kind == "rtstruct" else \
        seg_to_mask(mpath, ct, ct_dir, cfg.roi_names)
    c_img, c_mask = crop_to_mask(ct, mask, cfg.perturb.margin_mm)
    sigma = cfg.perturb.noise_sigma if cfg.perturb.noise_sigma is not None else estimate_noise_sigma(c_img)
    base_meta = {"meta_pixel_spacing": ct.GetSpacing()[0], "meta_slice_spacing": ct.GetSpacing()[2],
                 "meta_noise_sigma": round(sigma, 2)}
    rows = []
    for cond, fam, im, m in perturbations(ct, mask, cfg.perturb):
        feats = extract_from_images(params, im, m)
        rows.append({"case": case, "condition": cond, "family": fam, **base_meta,
                     "meta_mask_voxels": int(sitk.GetArrayViewFromImage(m).sum()), **feats})
    if cfg.simulate_thickness_mm:
        t_img, t_mask = simulate_thick_slices(c_img, c_mask, cfg.simulate_thickness_mm)
        r_img, r_mask = _resample_pair(t_img, t_mask, cfg.perturb.base_spacing, cfg.perturb)
        feats = extract_from_images(params, r_img, r_mask)
        rows.append({"case": case, "condition": f"sim_thick_{cfg.simulate_thickness_mm:g}mm", "family": "shift",
                     "meta_pixel_spacing": ct.GetSpacing()[0], "meta_slice_spacing": t_img.GetSpacing()[2],
                     "meta_noise_sigma": round(sigma, 2),
                     "meta_mask_voxels": int(sitk.GetArrayViewFromImage(r_mask).sum()), **feats})
    log.info("%s: %d conditions in %.0f s", case, len(rows), time.time() - t0)
    return rows


def extract_perturbed(root, params, cfg: AuditConfig) -> pd.DataFrame:
    cases = _find_cases(Path(root), cfg.prefer_seg)
    if not cases:
        raise RuntimeError(f"no <case>/CT + RTSTRUCT|SEG folders under {root}")
    jobs = [(c, ct, k, m, cfg, str(params)) for c, ct, k, m in cases]
    rows = []
    if cfg.jobs > 1:
        with ProcessPoolExecutor(cfg.jobs) as ex:
            futs = {ex.submit(_case_rows, j): j[0] for j in jobs}
            for fut, case in futs.items():
                try:
                    rows += fut.result()
                except Exception as e:
                    log.error("%s failed: %s", case, e)
    else:
        for j in jobs:
            try:
                rows += _case_rows(j)
            except Exception as e:
                log.error("%s failed: %s", j[0], e)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- ICC

def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("original_") or (
        c not in ("case", "condition", "family", "cohort") and not c.startswith(("meta_", "diagnostics_"))
        and pd.api.types.is_numeric_dtype(df[c]))]


def icc_table(df: pd.DataFrame, form: str = "1,1", robust_lower_bound: float = 0.90) -> pd.DataFrame:
    """Long table: one row per (feature, family) with ICC, 95% CI, Koo & Li
    category. Families other than ``chain`` are compared with the base
    condition; ``chain`` uses only the chained perturbations."""
    feats = feature_columns(df)
    pert = df[df["family"] != "shift"]
    out = []
    for fam in FAMILY_ORDER:
        if fam == "chain":
            sub = pert[pert["family"] == "chain"]
        else:
            sub = pert[pert["family"].isin(["base", fam])]
        if sub.empty or sub["condition"].nunique() < 2:
            continue
        for f in feats:
            Y = sub.pivot(index="case", columns="condition", values=f).dropna()
            r, lo, hi = icc(Y.to_numpy(), form)
            out.append({"feature": f, "family": fam, "icc": r, "ci_low": lo, "ci_high": hi,
                        "n_cases": len(Y), "k": Y.shape[1], "category": koo_li_category(r)})
    t = pd.DataFrame(out)
    t["robust"] = (t["family"] == "chain") & (t["ci_low"] >= robust_lower_bound)
    return t


# --------------------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "black", "axes.linewidth": 0.6,
                         "font.family": "DejaVu Sans"})
    return plt


def _short(f: str) -> str:
    return f.replace("original_", "")


def fig_heatmap(t: pd.DataFrame):
    plt = _plt()
    piv = t.pivot(index="feature", columns="family", values="icc")
    piv = piv[[c for c in FAMILY_ORDER if c in piv.columns]]
    order = piv["chain"].sort_values(ascending=False).index if "chain" in piv else piv.index
    piv = piv.loc[order]
    h = max(4.0, 0.085 * len(piv) + 1.2)
    fig, ax = plt.subplots(figsize=(5.2, h))
    im = ax.imshow(np.clip(piv.to_numpy(dtype=float), 0, 1), aspect="auto", cmap="Greys", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(piv)), [_short(f) for f in piv.index], fontsize=4.5)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("ICC (point estimate, clipped to 0-1)")
    ax.set_title("Feature ICC by perturbation family (sorted by chain ICC)", fontsize=8)
    fig.tight_layout()
    return fig


def fig_chain_ci(t: pd.DataFrame, lower: float):
    plt = _plt()
    c = t[t["family"] == "chain"].sort_values("icc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    x = np.arange(len(c))
    ax.vlines(x, c["ci_low"].clip(-0.5, 1), c["ci_high"].clip(-0.5, 1), color="0.6", lw=0.8)
    ax.plot(x, c["icc"].clip(-0.5, 1), "o", ms=2, color="black")
    ax.axhline(lower, color="black", ls="--", lw=0.6)
    ax.set_xlabel("features, ordered by chain ICC")
    ax.set_ylabel("ICC with 95% CI")
    ax.set_ylim(-0.5, 1.02)
    ax.set_xticks([])
    fig.tight_layout()
    return fig


def fig_spacing(rows):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.2))
    ax[0].hist([r["pixel_spacing_x"] for r in rows], bins=15, color="0.45", edgecolor="black", lw=0.4)
    ax[0].set_xlabel("in-plane pixel spacing (mm)")
    ax[0].set_ylabel("series")
    ax[1].hist([r["slice_spacing_measured"] for r in rows], bins=15, color="0.45", edgecolor="black", lw=0.4)
    ax[1].set_xlabel("measured slice spacing (mm)")
    fig.tight_layout()
    return fig


def fig_shift(res: ShiftResult):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1, 1.6]})
    fpr, tpr = res.roc
    ax[0].plot([0, 1], [0, 1], color="0.6", lw=0.6, ls="--")
    ax[0].plot(fpr, tpr, color="black", lw=1.2)
    ax[0].set_xlabel("false positive rate")
    ax[0].set_ylabel("true positive rate")
    ax[0].set_title(f"out-of-fold ROC, AUC {res.auc:.2f}", fontsize=8)
    ax[0].set_aspect("equal")
    d = res.drivers.head(12).iloc[::-1]
    ax[1].barh(range(len(d)), d["abs_coef"], color="0.45", edgecolor="black", lw=0.4)
    ax[1].set_yticks(range(len(d)), [_short(f) for f in d["feature"]], fontsize=6)
    ax[1].set_xlabel("|standardised coefficient|")
    ax[1].set_title("features driving the cohort prediction", fontsize=8)
    fig.tight_layout()
    return fig


def _png(fig, path: Path | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    if path is not None:
        path.write_bytes(buf.getvalue())
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- report

CSS = """
body{font-family:Georgia,'Times New Roman',serif;color:#111;max-width:60em;margin:2em auto;padding:0 1em;line-height:1.45}
h1{font-size:1.5em;margin-bottom:.2em} h2{font-size:1.15em;margin-top:2em;border-bottom:1px solid #999}
table{border-collapse:collapse;font-size:.85em;margin:.6em 0} th,td{border:1px solid #bbb;padding:.2em .5em;text-align:right}
th{background:#eee} td.l,th.l{text-align:left} code{font-size:.9em} img{max-width:100%}
p.note{font-size:.9em;color:#333}
"""


def _table(df: pd.DataFrame, left=("feature", "family", "category", "condition", "case")) -> str:
    head = "".join(f'<th class="{"l" if c in left else ""}">{html.escape(str(c))}</th>' for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, float):
                s = "" if not np.isfinite(v) else f"{v:.3f}"
            else:
                s = html.escape(_short(str(v)) if c == "feature" else str(v))
            cells.append(f'<td class="{"l" if c in left else ""}">{s}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def write_report(out: Path, df: pd.DataFrame, t: pd.DataFrame, spacing_rows, shift: ShiftResult | None,
                 cfg: AuditConfig, params_path, runtime_s: float, shift_label: str = "") -> Path:
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    cases = sorted(df["case"].unique())
    conds = df[df["family"] != "shift"]["condition"].unique()
    chain = t[t["family"] == "chain"]
    n_rob = int(chain["robust"].sum())

    cat_counts = (t.groupby(["family", "category"]).size().unstack(fill_value=0)
                  .reindex([f for f in FAMILY_ORDER if f in t["family"].unique()]))
    cat_counts = cat_counts[[c for c in ["excellent", "good", "moderate", "poor", "undefined"] if c in cat_counts.columns]]
    cat_counts.insert(0, "family", cat_counts.index)

    spc = t[t["family"] == "spacing"].set_index("feature")
    shortlist = chain[chain["robust"]].sort_values("ci_low", ascending=False)[["feature", "icc", "ci_low", "ci_high"]].copy()
    shortlist = shortlist.rename(columns={"icc": "chain_icc", "ci_low": "chain_low", "ci_high": "chain_high"})
    if len(spc):
        shortlist["spacing_icc"] = shortlist["feature"].map(spc["icc"])
        shortlist["spacing_low"] = shortlist["feature"].map(spc["ci_low"])
    n_both = int((shortlist.get("spacing_low", pd.Series(dtype=float)) >= cfg.robust_lower_bound).sum())
    base = df[df["condition"] == "base"].set_index("case")
    vol_col = "original_shape_VoxelVolume"
    if vol_col in base.columns and len(base) >= 4:
        from scipy.stats import spearmanr
        rho_vol = {f: spearmanr(base[f], base[vol_col]).statistic for f in feature_columns(df)}
        shortlist["rho_volume"] = shortlist["feature"].map(rho_vol)
    spacing_fragile = (spc.reset_index().sort_values("icc").head(15)[["feature", "icc", "ci_low", "ci_high", "category"]]
                       if len(spc) else None)
    fragile = chain.sort_values("icc").head(15)[["feature", "icc", "ci_low", "ci_high", "category"]]
    worst_family = (t[t["family"] != "chain"].groupby("family")["icc"].median().sort_values())

    p = []
    p.append(f"<h1>Radiomics feature reliability audit</h1>")
    p.append(f"<p class=note>ct-radiomics-preprocess {__version__}, generated {dt.datetime.now():%Y-%m-%d %H:%M} "
             f"(local time), runtime {runtime_s / 60:.1f} min.</p>")

    p.append("<h2>1. What was run</h2>")
    pc = cfg.perturb
    p.append(f"<p>{len(cases)} cases: {html.escape(', '.join(cases))}. {len(conds)} conditions per case "
             f"(base plus perturbations), {len(feature_columns(df))} features from "
             f"<code>{html.escape(Path(params_path).name)}</code>. Base grid {pc.base_spacing:g} mm isotropic, "
             f"{pc.interpolator} interpolation, HU clip {pc.hu_clip}, crop margin {pc.margin_mm:g} mm.</p>")
    p.append("<p>Perturbations: resampling to " + ", ".join(f"{s:g}" for s in pc.spacings) + " mm; rotation "
             + ", ".join(f"{a:+g}" for a in pc.rotations_deg) + f" degrees about the slice normal; grid translation "
             f"{pc.translation_frac:g} voxel; Gaussian noise at the estimated noise SD of each image; mask volume "
             + ", ".join(f"{v:+.0%}" for v in pc.volume_changes) + " (distance-based dilation/erosion); "
             f"contour randomisation (smooth field, SD {pc.contour_amp_mm:g} mm, correlation {pc.contour_sigma_mm:g} mm); "
             f"and {pc.n_chain} chained perturbations combining rotation (up to ±{pc.chain_max_rot_deg:g} degrees), "
             f"translation, noise, volume change (up to ±{pc.chain_max_volume_change:.0%}) and contour randomisation.</p>")
    p.append(f"<p>ICC form ({cfg.icc_form}) in Shrout &amp; Fleiss notation, with 95% confidence intervals "
             f"(McGraw &amp; Wong 1996). Categories follow Koo &amp; Li (2016) on the point estimate: "
             f"poor &lt; 0.5, moderate 0.5-0.75, good 0.75-0.9, excellent &ge; 0.9. A feature is called "
             f"<b>robust</b> when the lower 95% bound of its chain ICC is at least {cfg.robust_lower_bound:.2f}, "
             f"the criterion of Zwanenburg et al. (2019).</p>")

    p.append("<h2>2. Voxel spacing in the input</h2>")
    if spacing_rows:
        p.append(f"<pre>{html.escape(sp.summarize(spacing_rows))}</pre>")
        p.append(f'<img src="data:image/png;base64,{_png(fig_spacing(spacing_rows), figdir / "spacing.png")}">')

    p.append("<h2>3. Robustness</h2>")
    p.append(f"<p><b>{n_rob} of {len(chain)}</b> features meet the robustness criterion on the chained "
             f"perturbations. With {len(cases)} cases the confidence intervals are wide, so this is "
             f"conservative: some features miss the cut only because n is small. Resampling is kept out of the chain; "
             f"{n_both} of the robust features also have a lower bound of at least {cfg.robust_lower_bound:.2f} "
             f"across the spacing family. ICC also depends on how different the cases are from each other: a "
             f"cohort with very different tumour sizes makes high ICCs easier to reach.</p>")
    p.append("<p>Number of features per Koo &amp; Li category, by perturbation family:</p>" + _table(cat_counts.reset_index(drop=True)))
    if len(worst_family):
        p.append("<p>Median ICC per single-perturbation family: " + "; ".join(
            f"{html.escape(k)} {v:.3f}" for k, v in worst_family.items()) + ".</p>")
    p.append(f'<img style="max-width:34em" src="data:image/png;base64,{_png(fig_heatmap(t), figdir / "icc_heatmap.png")}">')
    p.append(f'<img src="data:image/png;base64,{_png(fig_chain_ci(t, cfg.robust_lower_bound), figdir / "chain_icc_ci.png")}">')
    if "spacing_low" in shortlist.columns and "rho_volume" in shortlist.columns:
        strict = shortlist[(shortlist["spacing_low"] >= cfg.robust_lower_bound) & (shortlist["rho_volume"].abs() < 0.8)]
        p.append(f"<h3>Strict shortlist ({len(strict)})</h3><p>Robust on the chained perturbations, lower bound "
                 f"&ge; {cfg.robust_lower_bound:.2f} across resampling as well, and |rho_volume| &lt; 0.8. This is the "
                 f"list to start from; the cut-offs are choices, not standards.</p>"
                 + (_table(strict) if len(strict) else "<p>None.</p>"))
        strict.to_csv(out / "shortlist_strict.csv", index=False)
    shortlist.to_csv(out / "shortlist_robust.csv", index=False)
    p.append(f"<h3>Robust on the chained perturbations ({len(shortlist)})</h3>" + (_table(shortlist) if len(shortlist) else "<p>None.</p>"))
    if "rho_volume" in shortlist.columns:
        p.append("<p class=note><code>rho_volume</code> is the Spearman correlation with tumour voxel volume across "
                 "cases at the base condition. Features that mostly track volume can look stable for that reason "
                 "alone (Welch et al. 2019 describe this trap for radiomic signatures).</p>")
    p.append("<h3>Least stable under the chained perturbations (15 lowest ICC)</h3>" + _table(fragile))
    if spacing_fragile is not None:
        p.append("<h3>Least stable under resampling (15 lowest spacing-family ICC)</h3>" + _table(spacing_fragile))

    p.append("<h2>4. Acquisition-shift probe</h2>")
    if shift is None:
        p.append("<p>Not run.</p>")
    else:
        p.append(f"<p>{html.escape(shift_label)}</p>")
        p.append(f"<p>Cross-validated logistic regression (standardised features, L2) predicting the cohort "
                 f"label: out-of-fold <b>domain AUC {shift.auc:.3f}</b>, label-permutation p = {shift.perm_p:.3f} "
                 f"({shift.n_perm} permutations{', labels shuffled within each case' if shift.grouped else ''}). "
                 f"{shift.n_samples} samples, {shift.n_features} features, "
                 f"{len(shift.fold_aucs)} folds{' grouped by case' if shift.grouped else ''}; fold AUCs "
                 + ", ".join(f"{a:.2f}" for a in shift.fold_aucs) + ".</p>")
        p.append(f'<img src="data:image/png;base64,{_png(fig_shift(shift), figdir / "shift_probe.png")}">')
        top = shift.drivers.head(10)[["feature", "coef", "univariate_auc"]]
        p.append("<h3>Top 10 drivers</h3>" + _table(top))
        rho_cols = [c for c in shift.spacing_corr.columns if c.startswith("rho_")]
        if rho_cols:
            sc = shift.spacing_corr.copy()
            sc["_abs"] = sc[rho_cols[0]].abs()
            sc = sc.sort_values("_abs", ascending=False).drop(columns="_abs").head(10)
            p.append(f"<h3>Strongest Spearman correlation with {html.escape(rho_cols[0][4:])}</h3>" + _table(sc))
        # robust features vs drivers
        rob = set(shortlist["feature"])
        top20 = list(shift.drivers.head(20)["feature"])
        both = [f for f in top20 if f in rob]
        p.append(f"<p>{len(both)} of the 20 strongest drivers are also on the robust shortlist"
                 + (": " + html.escape(", ".join(_short(f) for f in both)) if both else "") +
                 ". Perturbation robustness and acquisition sensitivity are different properties, and a "
                 "feature can have both.</p>")

    p.append("<h2>5. Caveats</h2><ul>"
             f"<li>{len(cases)} cases. ICC confidence intervals at this n are wide, and the shortlist will change with more data.</li>"
             "<li>Perturbations imitate some sources of variation (positioning, noise, delineation). They do not replace test-retest scans or a multi-site cohort.</li>"
             "<li>The contour randomisation is a smooth-field method, not the supervoxel method of Zwanenburg et al.</li>"
             "<li>Robustness says nothing about whether a feature is informative for any clinical question.</li></ul>")
    p.append("<h2>References</h2><ul>"
             "<li>Zwanenburg A, et al. Assessing robustness of radiomic features by image perturbation. Sci Rep 9, 614 (2019). doi:10.1038/s41598-018-36938-4</li>"
             "<li>Zwanenburg A, et al. The Image Biomarker Standardization Initiative. Radiology 295(2), 328-338 (2020). doi:10.1148/radiol.2020191145</li>"
             "<li>Koo TK, Li MY. A guideline of selecting and reporting intraclass correlation coefficients for reliability research. J Chiropr Med 15(2), 155-163 (2016). doi:10.1016/j.jcm.2016.02.012</li>"
             "<li>Shrout PE, Fleiss JL. Intraclass correlations: uses in assessing rater reliability. Psychol Bull 86(2), 420-428 (1979). doi:10.1037/0033-2909.86.2.420</li>"
             "<li>McGraw KO, Wong SP. Forming inferences about some intraclass correlation coefficients. Psychol Methods 1(1), 30-46 (1996). doi:10.1037/1082-989X.1.1.30</li>"
             "<li>Welch ML, et al. Vulnerabilities of radiomic signature development: the need for safeguards. Radiother Oncol 130, 2-9 (2019). doi:10.1016/j.radonc.2018.10.027</li>"
             "<li>van Griethuysen JJM, et al. Computational radiomics system to decode the radiographic phenotype. Cancer Res 77(21), e104-e107 (2017). doi:10.1158/0008-5472.CAN-17-0339</li></ul>")
    doc = f"<!doctype html><html><head><meta charset='utf-8'><title>Radiomics reliability audit</title><style>{CSS}</style></head><body>{''.join(p)}</body></html>"
    path = out / "report.html"
    path.write_text(doc)
    return path


# --------------------------------------------------------------------------- entry point

def run_audit(root, params, out, cfg: AuditConfig, reuse: bool = False,
              shift_table: str | None = None, cohort_col: str = "cohort", group_col: str | None = None) -> Path:
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    feats_csv = out / "perturbation_features.csv"
    if reuse and feats_csv.exists():
        df = pd.read_csv(feats_csv)
    else:
        df = extract_perturbed(root, params, cfg)
        df.to_csv(feats_csv, index=False)
    spacing_rows = sp.survey(root)
    sp.write_csv(spacing_rows, out / "spacing.csv")

    t = icc_table(df, cfg.icc_form, cfg.robust_lower_bound)
    t.to_csv(out / "icc.csv", index=False)

    shift, label = None, ""
    if shift_table:
        sdf = pd.read_csv(shift_table)
        shift = domain_probe(sdf, cohort_col, group_col, META + [c for c in sdf.columns if "spacing" in c.lower() or "thickness" in c.lower()], n_perm=cfg.n_perm)
        label = f"Cohorts from {Path(shift_table).name}, column '{cohort_col}'."
    elif (df["family"] == "shift").any():
        a = df[df["condition"] == "base"].assign(cohort="A_native")
        b = df[df["family"] == "shift"].assign(cohort="B_simulated")
        sdf = pd.concat([a, b], ignore_index=True)
        if sdf["case"].nunique() >= 4:
            shift = domain_probe(sdf, "cohort", "case", ["meta_slice_spacing"], n_perm=cfg.n_perm)
            label = (f"Simulated split: every case appears twice, once as acquired (cohort A) and once with slices "
                     f"averaged to {cfg.simulate_thickness_mm:g} mm before the same resampling to "
                     f"{cfg.perturb.base_spacing:g} mm (cohort B). Folds keep both versions of a case together, so "
                     f"the classifier is scored on patients it has not seen. This tests whether thick-slice "
                     f"acquisition leaves a mark that survives isotropic resampling; it is not a real two-site comparison.")
    if shift is not None:
        shift.drivers.to_csv(out / "shift_drivers.csv", index=False)
        shift.spacing_corr.to_csv(out / "shift_spacing_correlation.csv", index=False)
        (out / "shift_summary.json").write_text(json.dumps({
            "domain_auc": shift.auc, "perm_p": shift.perm_p, "n_perm": shift.n_perm, "fold_aucs": shift.fold_aucs,
            "n_samples": shift.n_samples, "n_features": shift.n_features, "classes": shift.classes,
            "grouped": shift.grouped}, indent=2))
    (out / "audit_config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    return write_report(out, df, t, spacing_rows, shift, cfg, params, time.time() - t0, label)
