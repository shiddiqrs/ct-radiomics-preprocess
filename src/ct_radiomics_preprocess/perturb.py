"""Image and mask perturbations for feature robustness.

The idea follows Zwanenburg et al. (2019, Sci Rep 9:614): instead of a
test-retest scan, create plausible variations of each image and mask and
check whether a feature still ranks patients the same way. Implemented here:

* resampling to other voxel spacings (family ``spacing``)
* rotation about the slice normal through the mask centroid (``rotation``)
* sub-voxel translation of the sampling grid (``translation``)
* additive Gaussian noise at the estimated image noise level (``noise``)
* mask growth / shrinkage to a set volume change, i.e. dilation or erosion
  measured in mm rather than whole voxels (``volume``)
* contour randomisation with a smooth random field added to the signed
  distance map, at constant volume (``contour``). Zwanenburg et al. used
  supervoxels for this; the smooth-field version here is simpler and is
  not the same method.
* ``chain``: several instances that combine rotation, translation, noise,
  volume change and contour randomisation, drawn at random.

Each family is applied on its own, starting from the same cropped native CT,
and everything ends on the same target spacing unless the family is
``spacing``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import SimpleITK as sitk

from .resample import _target_grid, clip_hu

_INTERP = {"linear": sitk.sitkLinear, "bspline": sitk.sitkBSpline}


@dataclass
class PerturbConfig:
    base_spacing: float = 1.0
    spacings: tuple[float, ...] = (1.5, 2.0)
    rotations_deg: tuple[float, ...] = (-10.0, 10.0)
    translation_frac: float = 0.5
    noise_sigma: float | None = None        # HU; None = estimate from the image
    volume_changes: tuple[float, ...] = (-0.1, 0.1)
    contour_random: bool = True
    contour_sigma_mm: float = 3.0
    contour_amp_mm: float = 1.0
    n_chain: int = 8
    chain_max_rot_deg: float = 15.0
    chain_max_volume_change: float = 0.1
    interpolator: str = "linear"
    pad_value: float = -1024.0
    hu_clip: tuple[float | None, float | None] | None = (-1024.0, 3071.0)
    margin_mm: float = 25.0
    seed: int = 0


# --------------------------------------------------------------------------- helpers

def crop_to_mask(img: sitk.Image, mask: sitk.Image, margin_mm: float) -> tuple[sitk.Image, sitk.Image]:
    """Crop image and mask to the mask bounding box plus a margin."""
    arr = sitk.GetArrayViewFromImage(mask)
    nz = np.argwhere(arr > 0)
    if nz.size == 0:
        raise ValueError("empty mask")
    lo_zyx, hi_zyx = nz.min(0), nz.max(0)
    sp = np.array(img.GetSpacing())[::-1]
    m = np.ceil(margin_mm / sp).astype(int)
    size_zyx = np.array(arr.shape)
    lo = np.maximum(lo_zyx - m, 0)
    hi = np.minimum(hi_zyx + m, size_zyx - 1)
    index = [int(v) for v in lo[::-1]]
    size = [int(v) for v in (hi - lo + 1)[::-1]]
    return sitk.RegionOfInterest(img, size, index), sitk.RegionOfInterest(mask, size, index)


def estimate_noise_sigma(img: sitk.Image, mask: sitk.Image | None = None) -> float:
    """Rough noise SD in HU: robust spread of differences between in-plane
    neighbours, over voxels above -500 HU (soft tissue). Edges are rare
    enough that the median absolute deviation mostly ignores them."""
    a = sitk.GetArrayFromImage(img).astype(np.float64)
    d = a[:, :, 1:] - a[:, :, :-1]
    sel = (a[:, :, 1:] > -500) & (a[:, :, :-1] > -500)
    d = d[sel]
    if d.size < 100:
        return 0.0
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(2.0))


def _centroid(mask: sitk.Image) -> tuple[float, float, float]:
    idx = np.argwhere(sitk.GetArrayViewFromImage(mask) > 0).mean(0)[::-1]
    return mask.TransformContinuousIndexToPhysicalPoint([float(v) for v in idx])


def _resample_pair(img, mask, spacing, cfg: PerturbConfig, transform=None, shift_frac=(0.0, 0.0, 0.0)):
    sp = (float(spacing),) * 3
    size, origin = _target_grid(img, sp)
    direction = np.array(img.GetDirection()).reshape(3, 3)
    origin = tuple(np.array(origin) + direction @ (np.array(shift_frac) * np.array(sp)))
    tx = transform or sitk.Transform()

    def run(im, interp, default, ptype):
        f = sitk.ResampleImageFilter()
        f.SetOutputSpacing(sp)
        f.SetSize(size)
        f.SetOutputOrigin(origin)
        f.SetOutputDirection(img.GetDirection())
        f.SetTransform(tx)
        f.SetInterpolator(interp)
        f.SetDefaultPixelValue(default)
        f.SetOutputPixelType(ptype)
        return f.Execute(im)

    out_img = run(img, _INTERP[cfg.interpolator], cfg.pad_value, sitk.sitkFloat32)
    out_mask = run(mask, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    if cfg.hu_clip is not None:
        out_img = clip_hu(out_img, *cfg.hu_clip)
    return out_img, out_mask


def adapt_mask(mask: sitk.Image, volume_change: float = 0.0, field: np.ndarray | None = None) -> sitk.Image:
    """Grow or shrink a mask to ``(1 + volume_change)`` times its volume,
    optionally after adding ``field`` (mm, same shape as the array) to the
    signed distance map. Voxels are taken in order of (distance + field), so
    the result follows the original surface at a fixed distance."""
    dist = sitk.GetArrayFromImage(
        sitk.SignedMaurerDistanceMap(mask, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    )
    score = dist if field is None else dist + field
    n0 = int((sitk.GetArrayViewFromImage(mask) > 0).sum())
    target = int(np.clip(round(n0 * (1.0 + volume_change)), 1, score.size))
    flat = score.ravel()
    order = np.argpartition(flat, target - 1)[:target]
    out = np.zeros(flat.size, dtype=np.uint8)
    out[order] = 1
    res = sitk.GetImageFromArray(out.reshape(score.shape))
    res.CopyInformation(mask)
    return res


def smooth_field(shape_zyx, spacing_xyz, sigma_mm: float, amp_mm: float, rng: np.random.Generator) -> np.ndarray:
    white = sitk.GetImageFromArray(rng.standard_normal(shape_zyx).astype(np.float32))
    white.SetSpacing(tuple(float(s) for s in spacing_xyz))
    sm = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(white, sigma_mm))
    sd = sm.std()
    return (sm / sd * amp_mm) if sd > 0 else sm


def _add_noise(img, sigma, rng):
    if sigma <= 0:
        return img
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    a = a + rng.normal(0.0, sigma, a.shape).astype(np.float32)
    out = sitk.GetImageFromArray(a)
    out.CopyInformation(img)
    return out


def _rotation(mask, angle_deg):
    t = sitk.Euler3DTransform()
    t.SetCenter(_centroid(mask))
    t.SetRotation(0.0, 0.0, np.deg2rad(angle_deg))
    return t


# --------------------------------------------------------------------------- generator

def perturbations(img: sitk.Image, mask: sitk.Image, cfg: PerturbConfig) -> Iterator[tuple[str, str, sitk.Image, sitk.Image]]:
    """Yield (condition, family, image, mask). ``img``/``mask`` are the native
    CT and its mask; they are cropped here first."""
    rng = np.random.default_rng(cfg.seed)
    img, mask = crop_to_mask(img, mask, cfg.margin_mm)
    s0 = cfg.base_spacing
    sigma = cfg.noise_sigma if cfg.noise_sigma is not None else estimate_noise_sigma(img)

    base_img, base_mask = _resample_pair(img, mask, s0, cfg)
    yield "base", "base", base_img, base_mask

    for s in cfg.spacings:
        yield f"spacing_{s:g}mm", "spacing", *_resample_pair(img, mask, s, cfg)
    for a in cfg.rotations_deg:
        yield f"rotation_{a:+g}deg", "rotation", *_resample_pair(img, mask, s0, cfg, _rotation(mask, a))
    if cfg.translation_frac:
        f = cfg.translation_frac
        yield f"translation_{f:g}vox", "translation", *_resample_pair(img, mask, s0, cfg, shift_frac=(f, f, f))
    if sigma > 0:
        yield "noise", "noise", *_resample_pair(_add_noise(img, sigma, rng), mask, s0, cfg)
    for v in cfg.volume_changes:
        yield f"volume_{v:+.0%}", "volume", base_img, adapt_mask(base_mask, v)
    if cfg.contour_random:
        shape = sitk.GetArrayViewFromImage(base_mask).shape
        fld = smooth_field(shape, base_mask.GetSpacing(), cfg.contour_sigma_mm, cfg.contour_amp_mm, rng)
        yield "contour_random", "contour", base_img, adapt_mask(base_mask, 0.0, fld)

    for i in range(cfg.n_chain):
        angle = rng.uniform(-cfg.chain_max_rot_deg, cfg.chain_max_rot_deg)
        shift = tuple(rng.choice([0.0, 0.25, 0.5, 0.75], 3))
        vol = rng.uniform(-cfg.chain_max_volume_change, cfg.chain_max_volume_change)
        noisy = _add_noise(img, sigma, rng)
        ci, cm = _resample_pair(noisy, mask, s0, cfg, _rotation(mask, angle), shift_frac=shift)
        fld = smooth_field(sitk.GetArrayViewFromImage(cm).shape, cm.GetSpacing(),
                           cfg.contour_sigma_mm, cfg.contour_amp_mm, rng) if cfg.contour_random else None
        yield f"chain_{i + 1:02d}", "chain", ci, adapt_mask(cm, vol, fld)


def simulate_thick_slices(img: sitk.Image, mask: sitk.Image, thickness_mm: float) -> tuple[sitk.Image, sitk.Image]:
    """Crude thick-slice acquisition: average groups of adjacent slices so
    each new slice covers ``thickness_mm``, sample one slice per group, and
    take the mask from the nearest original slice. Needs ``thickness_mm`` to
    be a whole multiple of the current slice spacing."""
    dz = img.GetSpacing()[2]
    g = int(round(thickness_mm / dz))
    if g < 2 or abs(g * dz - thickness_mm) > 0.05 * dz:
        raise ValueError(f"thickness {thickness_mm} mm is not a multiple (>=2) of slice spacing {dz:.3f} mm")
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    m = sitk.GetArrayFromImage(mask)
    nz = (a.shape[0] // g) * g
    thick = a[:nz].reshape(nz // g, g, *a.shape[1:]).mean(axis=1)
    out = sitk.GetImageFromArray(thick)
    out.SetSpacing((img.GetSpacing()[0], img.GetSpacing()[1], dz * g))
    direction = np.array(img.GetDirection()).reshape(3, 3)
    out.SetOrigin(tuple(np.array(img.GetOrigin()) + direction @ np.array([0.0, 0.0, dz * (g - 1) / 2.0])))
    out.SetDirection(img.GetDirection())
    mref = sitk.GetImageFromArray(np.zeros(thick.shape, np.uint8))
    mref.CopyInformation(out)
    f = sitk.ResampleImageFilter()
    f.SetReferenceImage(mref)
    f.SetInterpolator(sitk.sitkNearestNeighbor)
    f.SetOutputPixelType(sitk.sitkUInt8)
    m_img = sitk.GetImageFromArray(m.astype(np.uint8))
    m_img.CopyInformation(mask)
    return out, f.Execute(m_img)
