"""Voxel spacing / slice thickness survey across a cohort of DICOM CT series.

Only headers are read, so a few hundred series take seconds to minutes.
"""
from __future__ import annotations

import csv
import logging
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pydicom

log = logging.getLogger(__name__)

FIELDS = [
    "series_uid", "patient_id", "n_slices", "pixel_spacing_x", "pixel_spacing_y",
    "slice_thickness_tag", "slice_spacing_measured", "rows", "cols", "manufacturer", "model",
    "kernel", "path",
]


def survey(root: str | Path) -> list[dict]:
    """Group CT slices under ``root`` by series and compute spacing per series."""
    groups: dict[str, list[tuple[Path, pydicom.Dataset]]] = {}
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".dcm", ""):
            continue
        try:
            ds = pydicom.dcmread(str(p), stop_before_pixels=True)
        except Exception:
            continue
        if getattr(ds, "Modality", None) != "CT" or not hasattr(ds, "ImagePositionPatient"):
            continue
        groups.setdefault(str(ds.SeriesInstanceUID), []).append((p, ds))

    rows = []
    for uid, items in groups.items():
        ds0 = items[0][1]
        iop = np.array(ds0.ImageOrientationPatient, float)
        normal = np.cross(iop[:3], iop[3:])
        z = np.sort([float(np.dot(normal, np.array(d.ImagePositionPatient, float))) for _, d in items])
        measured = float(np.median(np.diff(z))) if len(z) > 1 else float("nan")
        ps = [float(v) for v in getattr(ds0, "PixelSpacing", [np.nan, np.nan])]
        rows.append({
            "series_uid": uid,
            "patient_id": str(getattr(ds0, "PatientID", "")),
            "n_slices": len(items),
            "pixel_spacing_x": ps[1],  # PixelSpacing is (row spacing, column spacing)
            "pixel_spacing_y": ps[0],
            "slice_thickness_tag": float(getattr(ds0, "SliceThickness", np.nan)),
            "slice_spacing_measured": round(measured, 4),
            "rows": int(ds0.Rows),
            "cols": int(ds0.Columns),
            "manufacturer": str(getattr(ds0, "Manufacturer", "")),
            "model": str(getattr(ds0, "ManufacturerModelName", "")),
            "kernel": str(getattr(ds0, "ConvolutionKernel", "")),
            "path": str(items[0][0].parent),
        })
    rows.sort(key=lambda r: (r["patient_id"], r["series_uid"]))
    return rows


def write_csv(rows: Iterable[dict], path: str | Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _describe(values: list[float]) -> str:
    v = np.array([x for x in values if np.isfinite(x)])
    if v.size == 0:
        return "n/a"
    q = np.percentile(v, [25, 50, 75])
    return f"min {v.min():.3f}  q1 {q[0]:.3f}  median {q[1]:.3f}  q3 {q[2]:.3f}  max {v.max():.3f}"


def summarize(rows: list[dict]) -> str:
    """Plain-text summary: distribution of in-plane spacing and slice spacing."""
    if not rows:
        return "no CT series found"
    inplane = [r["pixel_spacing_x"] for r in rows]
    thick = [r["slice_thickness_tag"] for r in rows]
    meas = [r["slice_spacing_measured"] for r in rows]
    lines = [
        f"series: {len(rows)}   patients: {len({r['patient_id'] for r in rows})}",
        f"in-plane pixel spacing (mm): {_describe(inplane)}",
        f"slice thickness tag (mm):    {_describe(thick)}",
        f"measured slice spacing (mm): {_describe(meas)}",
        "",
        "unique (in-plane x, slice spacing) combinations:",
    ]
    combos = Counter((round(r["pixel_spacing_x"], 3), round(r["slice_spacing_measured"], 2)) for r in rows)
    for (px, sz), n in sorted(combos.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {px:>7.3f} x {sz:>5.2f} mm : {n} series")
    mism = [r for r in rows if np.isfinite(r["slice_thickness_tag"]) and np.isfinite(r["slice_spacing_measured"])
            and abs(r["slice_thickness_tag"] - r["slice_spacing_measured"]) > 0.05]
    if mism:
        lines.append("")
        lines.append(f"{len(mism)} series where SliceThickness tag differs from measured slice spacing by >0.05 mm "
                     "(overlapping or gapped slices; use the measured value when resampling)")
    return "\n".join(lines)


def plot_histograms(rows: list[dict], out_png: str | Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("matplotlib is needed for --plot: pip install 'ct-radiomics-preprocess[plot]'") from e
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].hist([r["pixel_spacing_x"] for r in rows], bins=20, color="0.4")
    ax[0].set_xlabel("in-plane pixel spacing (mm)")
    ax[0].set_ylabel("series")
    ax[1].hist([r["slice_spacing_measured"] for r in rows], bins=20, color="0.4")
    ax[1].set_xlabel("measured slice spacing (mm)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
