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
            rows.append({"case": case_dir.name, **feats})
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
    ct, rt, seg = write_phantom(a.out, with_seg=not a.no_seg)
    print(f"CT: {ct}\nRTSTRUCT: {rt}\nSEG: {seg}")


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
    m.set_defaults(fn=cmd_phantom)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
