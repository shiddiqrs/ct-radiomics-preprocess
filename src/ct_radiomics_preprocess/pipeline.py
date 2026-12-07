"""One-case pipeline: DICOM -> NIfTI -> resample -> (optional) features."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Sequence

import SimpleITK as sitk

from . import __version__
from .dicom_io import read_ct_series, rtstruct_to_mask, seg_to_mask
from .resample import clip_hu, resample_image, resample_mask

log = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    image_interpolator: str = "linear"   # linear | bspline
    hu_clip: tuple[float | None, float | None] | None = None
    pad_value: float = -1024.0
    round_hu: bool = False
    roi_names: list[str] = field(default_factory=lambda: ["GTV-1"])
    ct_series_uid: str | None = None


def convert_case(
    ct_dir: str | Path,
    out_dir: str | Path,
    cfg: PreprocessConfig,
    rtstruct: str | Path | None = None,
    seg: str | Path | None = None,
) -> dict[str, Path]:
    """Convert and resample one case. Returns the written paths."""
    if (rtstruct is None) == (seg is None):
        raise ValueError("give exactly one of rtstruct or seg")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ct = read_ct_series(ct_dir, cfg.ct_series_uid)
    if rtstruct is not None:
        mask = rtstruct_to_mask(rtstruct, ct, cfg.roi_names)
        src = "RTSTRUCT"
    else:
        mask = seg_to_mask(seg, ct, ct_dir, cfg.roi_names, cfg.ct_series_uid)
        src = "SEG"
    n_native = int(sitk.GetArrayViewFromImage(mask).sum())
    if n_native == 0:
        raise RuntimeError("mask is empty after conversion")

    paths = {
        "image_native": out / "image_native.nii.gz",
        "mask_native": out / "mask_native.nii.gz",
        "image": out / "image.nii.gz",
        "mask": out / "mask.nii.gz",
        "provenance": out / "provenance.json",
    }
    sitk.WriteImage(ct, str(paths["image_native"]), useCompression=True)
    sitk.WriteImage(mask, str(paths["mask_native"]), useCompression=True)

    img_r = resample_image(ct, cfg.spacing, cfg.image_interpolator, cfg.pad_value, cfg.round_hu)
    if cfg.hu_clip is not None:
        img_r = clip_hu(img_r, *cfg.hu_clip)
    mask_r = resample_mask(mask, img_r)
    n_res = int(sitk.GetArrayViewFromImage(mask_r).sum())
    if n_res == 0:
        raise RuntimeError("mask vanished after resampling; target spacing too coarse for this ROI")
    sitk.WriteImage(img_r, str(paths["image"]), useCompression=True)
    sitk.WriteImage(mask_r, str(paths["mask"]), useCompression=True)

    prov = {
        "ct_preprocess_version": __version__,
        "simpleitk_version": sitk.Version_VersionString(),
        "mask_source": src,
        "config": asdict(cfg),
        "native": {"size": ct.GetSize(), "spacing": ct.GetSpacing(), "mask_voxels": n_native,
                   "mask_volume_mm3": n_native * _vox(ct)},
        "resampled": {"size": img_r.GetSize(), "spacing": img_r.GetSpacing(), "mask_voxels": n_res,
                      "mask_volume_mm3": n_res * _vox(img_r)},
    }
    paths["provenance"].write_text(json.dumps(prov, indent=2))
    log.info("native mask %.0f mm3, resampled mask %.0f mm3",
             prov["native"]["mask_volume_mm3"], prov["resampled"]["mask_volume_mm3"])
    return paths


def _vox(img: sitk.Image) -> float:
    s = img.GetSpacing()
    return s[0] * s[1] * s[2]
