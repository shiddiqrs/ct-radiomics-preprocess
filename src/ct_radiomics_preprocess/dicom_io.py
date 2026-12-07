"""Reading CT series, RTSTRUCT and SEG objects into SimpleITK images."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pydicom
from pydicom.dataset import Dataset
import SimpleITK as sitk

log = logging.getLogger(__name__)


class DicomError(RuntimeError):
    pass


def _dcm_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in (".dcm", ""))


def _read_header(p: Path):
    try:
        return pydicom.dcmread(str(p), stop_before_pixels=True, force=False)
    except Exception:
        return None


def find_ct_series(path: str | Path) -> dict[str, list[Path]]:
    """Group the CT slices under ``path`` by SeriesInstanceUID."""
    series: dict[str, list[Path]] = {}
    for f in _dcm_files(Path(path)):
        ds = _read_header(f)
        if ds is None or getattr(ds, "Modality", None) != "CT":
            continue
        if not hasattr(ds, "ImagePositionPatient"):
            continue
        series.setdefault(str(ds.SeriesInstanceUID), []).append(f)
    return series


def _sort_slices(files: Sequence[Path]) -> list[Path]:
    """Order slices along the slice normal, not by file name or InstanceNumber."""
    heads = [(f, _read_header(f)) for f in files]
    iop = np.array(heads[0][1].ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    keyed = []
    for f, ds in heads:
        pos = np.array(ds.ImagePositionPatient, dtype=float)
        keyed.append((float(np.dot(normal, pos)), f))
    keyed.sort(key=lambda t: t[0])
    return [f for _, f in keyed]


def _layout(files: Sequence[Path]):
    """Slice positions along the normal for slices already sorted.

    Returns (z, dz, idx, n): positions, nominal spacing (median gap), the grid
    index of every file, and the number of grid slices. Gaps that are whole
    multiples of dz (a missing slice) are allowed; anything else raises.
    """
    iop = np.array(_read_header(files[0]).ImageOrientationPatient, dtype=float)
    normal = np.cross(iop[:3], iop[3:])
    z = np.array([np.dot(normal, np.array(_read_header(f).ImagePositionPatient, float)) for f in files])
    if len(z) < 2:
        return z, 1.0, np.zeros(len(z), int), len(z)
    dz = float(np.median(np.diff(z)))
    ratio = (z - z[0]) / dz
    idx = np.rint(ratio).astype(int)
    if np.abs(ratio - idx).max() > 0.02:
        raise DicomError(
            f"slice positions are not on a regular grid (nominal spacing {dz:.3f} mm); "
            "cannot build a volume without guessing"
        )
    return z, dz, idx, int(idx[-1]) + 1


def read_ct_series(path: str | Path, series_uid: str | None = None) -> sitk.Image:
    """Read one CT series as a float32 image in Hounsfield units.

    If the folder contains several CT series, ``series_uid`` must be given.
    Slice order comes from ImagePositionPatient, not file names. If whole
    slices are missing (a gap of 2x or more the nominal spacing), the volume
    is put on the regular grid and the missing slices are filled by linear
    interpolation between their neighbours; a warning says how many.
    """
    series = find_ct_series(path)
    if not series:
        raise DicomError(f"no CT slices found under {path}")
    if series_uid is None:
        if len(series) > 1:
            raise DicomError(
                f"{len(series)} CT series under {path}; pass series_uid. Found: " + ", ".join(sorted(series))
            )
        series_uid = next(iter(series))
    files = _sort_slices(series[series_uid])
    z, dz, idx, n = _layout(files)

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames([str(f) for f in files])
    img = sitk.Cast(reader.Execute(), sitk.sitkFloat32)
    sx, sy, _ = img.GetSpacing()
    arr = sitk.GetArrayFromImage(img)
    if n != len(files):
        full = np.full((n,) + arr.shape[1:], np.nan, dtype=np.float32)
        full[idx] = arr
        missing = np.setdiff1d(np.arange(n), idx)
        for m in missing:
            lo = idx[idx < m].max()
            hi = idx[idx > m].min()
            w = (m - lo) / (hi - lo)
            full[m] = (1 - w) * full[lo] + w * full[hi]
        log.warning(
            "%s: %d missing slice(s) at grid index %s filled by linear interpolation",
            series_uid, len(missing), missing.tolist(),
        )
        arr = full
    out = sitk.GetImageFromArray(arr)
    out.SetOrigin(img.GetOrigin())
    out.SetDirection(img.GetDirection())
    out.SetSpacing((sx, sy, abs(dz)))
    return out


def _slice_index_map(ct: sitk.Image, ct_dir: str | Path, series_uid: str | None):
    """SOPInstanceUID -> slice index on the grid used by read_ct_series."""
    series = find_ct_series(ct_dir)
    uid = series_uid or next(iter(series))
    files = _sort_slices(series[uid])
    _, _, idx, _ = _layout(files)
    return {str(_read_header(f).SOPInstanceUID): int(i) for f, i in zip(files, idx)}


# --------------------------------------------------------------------------- RTSTRUCT

def list_rtstruct_rois(rtstruct_path: str | Path) -> list[str]:
    ds = pydicom.dcmread(str(_single_file(rtstruct_path)))
    return [str(r.ROIName) for r in ds.StructureSetROISequence]


def _single_file(p: str | Path) -> Path:
    p = Path(p)
    if p.is_file():
        return p
    cands = [f for f in _dcm_files(p) if f.suffix.lower() == ".dcm"] or _dcm_files(p)
    if len(cands) != 1:
        raise DicomError(f"expected one DICOM file under {p}, found {len(cands)}")
    return cands[0]


def _fill_polygon(shape_rc: tuple[int, int], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Even-odd polygon fill in index space; pixel centres are at integers."""
    rows, cols = shape_rc
    out = np.zeros((rows, cols), dtype=bool)
    x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), cols - 1))
    y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), rows - 1))
    if x1 < x0 or y1 < y0:
        return out
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    inside = np.zeros(gx.shape, dtype=bool)
    xj, yj = xs[-1], ys[-1]
    for xi, yi in zip(xs, ys):
        if yi != yj:
            crosses = ((yi > gy) != (yj > gy)) & (gx < (xj - xi) * (gy - yi) / (yj - yi) + xi)
            inside ^= crosses
        xj, yj = xi, yi
    out[y0 : y1 + 1, x0 : x1 + 1] = inside
    return out


def rtstruct_to_mask(
    rtstruct_path: str | Path,
    ct: sitk.Image,
    roi_names: Iterable[str],
    z_tol_slices: float = 0.5,
) -> sitk.Image:
    """Rasterise the named ROIs (union) onto the CT grid. Returns uint8 0/1.

    ROI names are matched case-insensitively and exactly. Contours on the same
    slice are combined with an even-odd rule, so holes drawn as inner contours
    stay holes.
    """
    ds = pydicom.dcmread(str(_single_file(rtstruct_path)))
    wanted = {n.lower() for n in roi_names}
    numbers = {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}
    chosen = {n for n, name in numbers.items() if name.lower() in wanted}
    if not chosen:
        raise DicomError(f"none of {sorted(wanted)} in RTSTRUCT; available: {sorted(numbers.values())}")

    nx, ny, nz = ct.GetSize()
    arr = np.zeros((nz, ny, nx), dtype=bool)
    n_contours = 0
    for roi in ds.ROIContourSequence:
        if int(roi.ReferencedROINumber) not in chosen:
            continue
        for c in getattr(roi, "ContourSequence", []):
            if "CLOSED" not in str(c.ContourGeometricType).upper():
                continue
            pts = np.array(c.ContourData, dtype=float).reshape(-1, 3)
            idx = np.array([ct.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in pts])
            kz = float(np.mean(idx[:, 2]))
            k = int(round(kz))
            if abs(kz - k) > z_tol_slices or not (0 <= k < nz):
                log.warning("contour at slice index %.2f is outside the volume or off-grid; skipped", kz)
                continue
            arr[k] ^= _fill_polygon((ny, nx), idx[:, 0], idx[:, 1])
            n_contours += 1
    if n_contours == 0:
        raise DicomError("selected ROIs have no usable closed planar contours")
    mask = sitk.GetImageFromArray(arr.astype(np.uint8))
    mask.CopyInformation(ct)
    return mask


# --------------------------------------------------------------------------- SEG

def list_seg_segments(seg_path: str | Path) -> list[tuple[int, str, str]]:
    """(number, label, description) per segment."""
    ds = pydicom.dcmread(str(_single_file(seg_path)))
    return [(int(s.SegmentNumber), str(s.SegmentLabel), str(getattr(s, "SegmentDescription", "")))
            for s in ds.SegmentSequence]


def _fg(per_frame, shared, name):
    """Functional group item: per-frame first, then shared."""
    if name in per_frame:
        return per_frame[name].value
    if name in shared:
        return shared[name].value
    raise KeyError(name)


def seg_to_mask(
    seg_path: str | Path,
    ct: sitk.Image,
    ct_dir: str | Path,
    segments: Iterable[int | str],
    ct_series_uid: str | None = None,
) -> sitk.Image:
    """Convert DICOM-SEG segments (union) to a uint8 mask on the CT grid.

    Frames are placed using the referenced source SOP instance when present,
    otherwise using ImagePositionPatient.
    """
    ds = pydicom.dcmread(str(_single_file(seg_path)))
    # Segment numbers are not stable between patients (in NSCLC-Radiomics the
    # GTV is segment 1 for one patient and 2 for another), and the clinical ROI
    # name can sit in SegmentDescription while SegmentLabel holds a generic
    # term, so names are matched against both.
    by_num = {int(s.SegmentNumber): (str(s.SegmentLabel), str(getattr(s, "SegmentDescription", "")))
              for s in ds.SegmentSequence}
    chosen: set[int] = set()
    for s in segments:
        if isinstance(s, int) or (isinstance(s, str) and s.isdigit()):
            if int(s) in by_num:
                chosen.add(int(s))
        else:
            want = str(s).lower()
            chosen.update(n for n, names in by_num.items() if want in (names[0].lower(), names[1].lower()))
    if not chosen:
        raise DicomError(f"segments {list(segments)} not in SEG; available: {by_num}")

    px = ds.pixel_array
    if px.ndim == 2:
        px = px[None]
    nx, ny, nz = ct.GetSize()
    if px.shape[1:] != (ny, nx):
        raise DicomError(f"SEG frame size {px.shape[1:]} differs from CT grid {(ny, nx)}")
    sop_to_k = _slice_index_map(ct, ct_dir, ct_series_uid)

    arr = np.zeros((nz, ny, nx), dtype=bool)
    shared = ds.SharedFunctionalGroupsSequence[0] if "SharedFunctionalGroupsSequence" in ds else Dataset()
    for i, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        seg_no = int(_fg(fg, shared, "SegmentIdentificationSequence")[0].ReferencedSegmentNumber)
        if seg_no not in chosen:
            continue
        k = None
        try:
            ref = _fg(fg, shared, "DerivationImageSequence")[0].SourceImageSequence[0].ReferencedSOPInstanceUID
            k = sop_to_k.get(str(ref))
        except (AttributeError, IndexError, KeyError):
            pass
        if k is None:
            pos = [float(v) for v in _fg(fg, shared, "PlanePositionSequence")[0].ImagePositionPatient]
            kz = ct.TransformPhysicalPointToContinuousIndex(pos)[2]
            k = int(round(kz))
            if abs(kz - k) > 0.5 or not (0 <= k < nz):
                log.warning("SEG frame %d does not match a CT slice; skipped", i)
                continue
        arr[k] |= px[i].astype(bool)
    mask = sitk.GetImageFromArray(arr.astype(np.uint8))
    mask.CopyInformation(ct)
    return mask
