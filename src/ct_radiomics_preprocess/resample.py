"""Isotropic resampling and HU clipping."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import SimpleITK as sitk

_INTERP = {
    "linear": sitk.sitkLinear,
    "bspline": sitk.sitkBSpline,
    "nearest": sitk.sitkNearestNeighbor,
}


def _spacing3(spacing: float | Sequence[float]) -> tuple[float, float, float]:
    if np.isscalar(spacing):
        return (float(spacing),) * 3
    s = tuple(float(v) for v in spacing)
    if len(s) != 3:
        raise ValueError("spacing must be one value or three (x, y, z)")
    return s  # type: ignore[return-value]


def _target_grid(img: sitk.Image, spacing: tuple[float, float, float]):
    """Output size and origin, following the IBSI convention: n_out =
    ceil(n_in * s_in / s_out) per axis, with the output grid centred on the
    input grid (so the extra margin is split between both ends)."""
    n_in = np.array(img.GetSize())
    s_in = np.array(img.GetSpacing())
    s_out = np.array(spacing)
    # tiny tolerance so 3 * 1.0 / 1.0 style ratios do not round up from float noise
    n_out = np.maximum(1, np.ceil(n_in * s_in / s_out - 1e-6).astype(int))
    offset = ((n_in - 1) * s_in - (n_out - 1) * s_out) / 2.0   # mm along each image axis
    direction = np.array(img.GetDirection()).reshape(3, 3)
    origin = np.array(img.GetOrigin()) + direction @ offset
    return [int(v) for v in n_out], tuple(float(v) for v in origin)


def resample_image(
    img: sitk.Image,
    spacing: float | Sequence[float] = 1.0,
    interpolator: str = "linear",
    pad_value: float = -1024.0,
    round_hu: bool = False,
) -> sitk.Image:
    """Resample a CT to the given spacing (mm).

    Voxels outside the original field of view get ``pad_value``. With
    ``round_hu`` the interpolated values are rounded to integers, which is
    what IBSI suggests for CT. Cubic B-spline can overshoot at sharp edges
    (air/bone); clip afterwards with :func:`clip_hu` if that matters.
    """
    if interpolator not in ("linear", "bspline"):
        raise ValueError("image interpolator must be 'linear' or 'bspline'")
    sp = _spacing3(spacing)
    size, origin = _target_grid(img, sp)
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(sp)
    f.SetSize(size)
    f.SetOutputOrigin(origin)
    f.SetOutputDirection(img.GetDirection())
    f.SetInterpolator(_INTERP[interpolator])
    f.SetDefaultPixelValue(float(pad_value))
    f.SetOutputPixelType(sitk.sitkFloat32)
    out = f.Execute(img)
    if round_hu:
        arr = np.rint(sitk.GetArrayFromImage(out)).astype(np.float32)
        rounded = sitk.GetImageFromArray(arr)
        rounded.CopyInformation(out)
        out = rounded
    return out


def resample_mask(mask: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Nearest-neighbour resampling of a label mask onto ``reference``'s grid."""
    f = sitk.ResampleImageFilter()
    f.SetReferenceImage(reference)
    f.SetInterpolator(sitk.sitkNearestNeighbor)
    f.SetDefaultPixelValue(0)
    f.SetOutputPixelType(sitk.sitkUInt8)
    return f.Execute(mask)


def clip_hu(img: sitk.Image, lower: float | None, upper: float | None) -> sitk.Image:
    """Clip intensities to [lower, upper]; either bound may be None."""
    if lower is None and upper is None:
        return img
    arr = sitk.GetArrayFromImage(img)
    arr = np.clip(arr, lower if lower is not None else -np.inf, upper if upper is not None else np.inf)
    out = sitk.GetImageFromArray(arr.astype(np.float32))
    out.CopyInformation(img)
    return out
