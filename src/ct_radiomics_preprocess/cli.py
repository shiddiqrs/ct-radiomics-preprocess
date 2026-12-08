"""Command line interface: ``ctprep <command>``."""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import yaml

from . import __version__


def _spacing(s: str):
    vals = [float(v) for v in s.split(",")]
    if len(vals) == 1:
        vals *= 3
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("spacing: one value or x,y,z")
    return tuple(vals)


def _add_preprocess_args(p):
    p.add_argument("--spacing", type=_spacing, default=(1.0, 1.0, 1.0), help="target spacing in mm, e.g. 1 or 1,1,2 (default 1)")
    p.add_argument("--interp", choices=["linear", "bspline"], default="linear", help="image interpolation (masks always nearest)")
    p.add_argument("--clip-min", type=float, default=None, help="clip HU from below after resampling, e.g. -1024")
    p.add_argument("--clip-max", type=float, default=None, help="clip HU from above after resampling, e.g. 3071")
    p.add_argument("--round-hu", action="store_true", help="round resampled intensities to integers (IBSI suggestion for CT)")
    p.add_argument("--pad", type=float, default=-1024.0, help="value outside the original field of view (default -1024)")
    p.add_argument("--roi", action="append", help="RTSTRUCT ROI name or SEG segment label/number; repeat to merge (default GTV-1)")
    p.add_argument("--ct-series", default=None, help="SeriesInstanceUID if the CT folder holds several series")


def _cfg(a):
    from .pipeline import PreprocessConfig
    return PreprocessConfig(spacing=a.spacing, image_interpolator=a.interp, hu_clip=(a.clip_min, a.clip_max) if (a.clip_min is not None or a.clip_max is not None) else None,
                            pad_value=a.pad, round_hu=a.round_hu, roi_names=a.roi or ["GTV-1"], ct_series_uid=a.ct_series)


def cmd_convert(a):
    from .pipeline import convert_case
    paths = convert_case(a.ct, a.out, _cfg(a), rtstruct=a.rtstruct, seg=a.seg)
    for k, v in paths.items():
        print(f"{k}: {v}")


def cmd_extract(a):
    from .features import extract_features
    feats = extract_features(a.image, a.mask, a.params, a.label)
    row = {"case": a.case or Path(a.image).parent.name, **feats}
    _write_rows([row], a.out)
    print(f"{len(feats)} entries written to {a.out}")


def _write_rows(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cmd_run(a):
    from .features import extract_features
    from .pipeline import convert_case
    out = Path(a.out)
    paths = convert_case(a.ct, out / a.case, _cfg(a), rtstruct=a.rtstruct, seg=a.seg)
    feats = extract_features(paths["image"], paths["mask"], a.params)
    _write_rows([{"case": a.case, **feats}], out / a.case / "features.csv")
    print(f"done: {out / a.case}")


def cmd_cohort(a):
    """Run ``run`` over a folder laid out as <root>/<case>/{CT,RTSTRUCT|SEG}/ (as written by ``download``)."""
    from .features import extract_features
    from .pipeline import convert_case
    root, out = Path(a.root), Path(a.out)
    rows = []
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        kind = "RTSTRUCT" if (case_dir / "RTSTRUCT").exists() and not a.prefer_seg else "SEG"
        try:
            paths = convert_case(case_dir / "CT", out / case_dir.name, _cfg(a),
                                 **{kind.lower(): case_dir / kind})
            feats = extract_features(paths["image"], paths["mask"], a.params)
            import json
            nat = json.loads(paths["provenance"].read_text())["native"]["spacing"]
            rows.append({"case": case_dir.name, "meta_pixel_spacing": nat[0], "meta_slice_spacing": nat[2], **feats})
        except Exception as e:  # keep going, report at the end
            logging.error("%s failed: %s", case_dir.name, e)
    if rows:
        _write_rows(rows, out / "features.csv")
    print(f"{len(rows)} cases written to {out / 'features.csv'}")


def cmd_spacing(a):
    from . import spacing as sp
    rows = sp.survey(a.root)
    print(sp.summarize(rows))
    if a.csv:
        sp.write_csv(rows, a.csv)
    if a.plot:
        sp.plot_histograms(rows, a.plot)


def cmd_download(a):
    from .download import download_patient
    for pid in a.patients:
        print(download_patient(pid, a.out))


def cmd_phantom(a):
    from .phantom import write_phantom
    if a.cases:
        import numpy as np
        rng = np.random.default_rng(a.seed)
        for i in range(a.cases):
            pid = f"PHANTOM-{i + 1:03d}"
            write_phantom(Path(a.out) / pid, patient_id=pid, with_seg=not a.no_seg, seed=a.seed + i,
                          lesion_radius_mm=float(rng.uniform(7, 15)), texture=float(rng.uniform(5, 40)))
        print(f"{a.cases} phantom cases under {a.out}")
        return
    ct, rt, seg = write_phantom(a.out, with_seg=not a.no_seg)
    print(f"CT: {ct}\nRTSTRUCT: {rt}\nSEG: {seg}")


def _floats(s):
    return tuple(float(v) for v in s.split(",") if v != "")


def cmd_audit(a):
    from .audit import AuditConfig, run_audit
    from .perturb import PerturbConfig
    pc = PerturbConfig(base_spacing=a.spacing, spacings=_floats(a.spacings), rotations_deg=_floats(a.rotations),
                       translation_frac=a.translation, noise_sigma=a.noise_sigma, volume_changes=_floats(a.volumes),
                       contour_random=not a.no_contour, n_chain=a.n_chain, interpolator=a.interp, seed=a.seed)
    cfg = AuditConfig(perturb=pc, icc_form=a.icc, robust_lower_bound=a.robust_lower, roi_names=a.roi or ["GTV-1"],
                      prefer_seg=a.prefer_seg, simulate_thickness_mm=a.simulate_thickness or None, jobs=a.jobs,
                      n_perm=a.n_perm)
    path = run_audit(a.root, a.params, a.out, cfg, reuse=a.reuse, shift_table=a.shift_table,
                     cohort_col=a.cohort_col, group_col=a.group_col)
    print(f"report: {path}")


def cmd_shift(a):
    import pandas as pd
    from .shift import domain_probe
    frames = []
    if a.table:
        frames.append(pd.read_csv(a.table))
        col = a.cohort_col
    else:
        col = "cohort"
        for f in a.features:
            df_f = pd.read_csv(f)
            frames.append(pd.concat([df_f, pd.Series(Path(f).stem, index=df_f.index, name="cohort")], axis=1))
    df = pd.concat(frames, ignore_index=True)
    res = domain_probe(df, col, a.group_col, a.meta or [], n_perm=a.n_perm)
    print(f"cohorts: {res.classes}  n={res.n_samples}  features={res.n_features}")
    print(f"domain AUC (out-of-fold): {res.auc:.3f}   permutation p = {res.perm_p:.3f} ({res.n_perm} permutations)")
    print("top drivers:")
    print(res.drivers.head(10).to_string(index=False))
    if a.out:
        res.drivers.to_csv(a.out, index=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="ctprep", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="DICOM CT + RTSTRUCT/SEG -> NIfTI, resampled")
    c.add_argument("--ct", required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--rtstruct")
    g.add_argument("--seg")
    c.add_argument("--out", required=True)
    _add_preprocess_args(c)
    c.set_defaults(fn=cmd_convert)

    e = sub.add_parser("extract", help="PyRadiomics on one image/mask pair")
    e.add_argument("--image", required=True)
    e.add_argument("--mask", required=True)
    e.add_argument("--params", required=True, help="PyRadiomics YAML")
    e.add_argument("--label", type=int, default=1)
    e.add_argument("--case")
    e.add_argument("--out", required=True)
    e.set_defaults(fn=cmd_extract)

    r = sub.add_parser("run", help="convert + resample + extract for one case")
    r.add_argument("--ct", required=True)
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--rtstruct")
    g.add_argument("--seg")
    r.add_argument("--case", required=True)
    r.add_argument("--params", required=True)
    r.add_argument("--out", required=True)
    _add_preprocess_args(r)
    r.set_defaults(fn=cmd_run)

    h = sub.add_parser("cohort", help="run over <root>/<case>/{CT,RTSTRUCT,SEG}")
    h.add_argument("--root", required=True)
    h.add_argument("--params", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--prefer-seg", action="store_true")
    _add_preprocess_args(h)
    h.set_defaults(fn=cmd_cohort)

    s = sub.add_parser("spacing", help="voxel spacing / slice thickness report over a folder of DICOM")
    s.add_argument("root")
    s.add_argument("--csv")
    s.add_argument("--plot", help="PNG path (needs the 'plot' extra)")
    s.set_defaults(fn=cmd_spacing)

    d = sub.add_parser("download", help="fetch NSCLC-Radiomics (Lung1) patients from TCIA")
    d.add_argument("patients", nargs="+", help="e.g. LUNG1-001 LUNG1-002")
    d.add_argument("--out", default="data/raw")
    d.set_defaults(fn=cmd_download)

    m = sub.add_parser("make-phantom", help="write a synthetic DICOM phantom for trying the pipeline")
    m.add_argument("--out", required=True)
    m.add_argument("--no-seg", action="store_true")
    m.add_argument("--cases", type=int, default=0, help="write N cases as <out>/PHANTOM-xxx/ with varied lesions")
    m.add_argument("--seed", type=int, default=0)
    m.set_defaults(fn=cmd_phantom)

    au = sub.add_parser("audit", help="perturbation robustness + spacing + shift probe, as an HTML report")
    au.add_argument("--root", required=True, help="folder of <case>/{CT,RTSTRUCT|SEG}")
    au.add_argument("--params", required=True)
    au.add_argument("--out", required=True)
    au.add_argument("--spacing", type=float, default=1.0, help="base isotropic spacing, mm")
    au.add_argument("--spacings", default="1.5,2.0", help="other spacings for the spacing family")
    au.add_argument("--rotations", default="-10,10", help="degrees")
    au.add_argument("--translation", type=float, default=0.5, help="grid shift in voxels (0 to skip)")
    au.add_argument("--noise-sigma", type=float, default=None, help="HU; default estimates it per image")
    au.add_argument("--volumes", default="-0.1,0.1", help="fractional mask volume changes")
    au.add_argument("--no-contour", action="store_true", help="skip contour randomisation")
    au.add_argument("--n-chain", type=int, default=8)
    au.add_argument("--interp", choices=["linear", "bspline"], default="linear")
    au.add_argument("--icc", choices=["1,1", "2,1", "3,1"], default="1,1")
    au.add_argument("--robust-lower", type=float, default=0.90, help="lower 95%% CI bound for 'robust'")
    au.add_argument("--simulate-thickness", type=float, default=6.0,
                    help="mm; build a simulated thick-slice cohort for the shift probe (0 to skip)")
    au.add_argument("--shift-table", help="CSV of features from 2 cohorts, instead of the simulated split")
    au.add_argument("--cohort-col", default="cohort")
    au.add_argument("--group-col", default=None)
    au.add_argument("--n-perm", type=int, default=200)
    au.add_argument("--roi", action="append")
    au.add_argument("--prefer-seg", action="store_true")
    au.add_argument("--jobs", type=int, default=1)
    au.add_argument("--seed", type=int, default=0)
    au.add_argument("--reuse", action="store_true", help="reuse perturbation_features.csv in --out if present")
    au.set_defaults(fn=cmd_audit)

    sh = sub.add_parser("shift", help="domain AUC: can features predict the cohort?")
    gsh = sh.add_mutually_exclusive_group(required=True)
    gsh.add_argument("--features", nargs="+", help="one feature CSV per cohort (file name = cohort)")
    gsh.add_argument("--table", help="one CSV with a cohort column")
    sh.add_argument("--cohort-col", default="cohort")
    sh.add_argument("--group-col")
    sh.add_argument("--meta", action="append", help="column to correlate features with, e.g. slice spacing")
    sh.add_argument("--n-perm", type=int, default=200)
    sh.add_argument("--out", help="CSV for the driver table")
    sh.set_defaults(fn=cmd_shift)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
