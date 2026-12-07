import json
import logging

import numpy as np
import pytest
import SimpleITK as sitk

from ct_radiomics_preprocess import spacing as sp
from ct_radiomics_preprocess.cli import main
from ct_radiomics_preprocess.dicom_io import (
    DicomError, list_rtstruct_rois, list_seg_segments, read_ct_series, rtstruct_to_mask, seg_to_mask,
)
from ct_radiomics_preprocess.pipeline import PreprocessConfig, convert_case
from ct_radiomics_preprocess.resample import clip_hu, resample_image, resample_mask


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum() / (a | b).sum()


def test_read_ct_geometry(phantom):
    ct = read_ct_series(phantom["ct"])
    assert ct.GetSize() == (96, 96, 40)
    assert ct.GetSpacing() == pytest.approx((0.9, 0.9, 3.0))
    arr = sitk.GetArrayFromImage(ct)
    assert arr.min() <= -990 and arr.max() < 200  # air to soft tissue


def test_slice_order_does_not_depend_on_file_names(phantom, tmp_path):
    # copy slices under reversed names; geometry and content must not change
    files = sorted(phantom["ct"].glob("*.dcm"))
    for i, f in enumerate(reversed(files)):
        (tmp_path / f"s{i:03d}.dcm").write_bytes(f.read_bytes())
    a = sitk.GetArrayFromImage(read_ct_series(phantom["ct"]))
    b = sitk.GetArrayFromImage(read_ct_series(tmp_path))
    assert np.array_equal(a, b)


def test_rtstruct_and_seg_agree_with_ground_truth(phantom):
    ct = read_ct_series(phantom["ct"])
    assert list_rtstruct_rois(phantom["rtstruct"]) == ["GTV-1"]
    assert list_seg_segments(phantom["seg"])[0][:2] == (1, "GTV-1")
    m_rt = sitk.GetArrayFromImage(rtstruct_to_mask(phantom["rtstruct"], ct, ["gtv-1"]))
    m_seg = sitk.GetArrayFromImage(seg_to_mask(phantom["seg"], ct, phantom["ct"], ["GTV-1"]))
    truth = phantom["lesion"]
    assert np.array_equal(m_seg.astype(bool), truth)       # SEG is lossless
    assert iou(m_rt, truth) > 0.97                          # polygon -> raster
    assert iou(m_rt, m_seg) > 0.97


def test_unknown_roi_raises(phantom):
    ct = read_ct_series(phantom["ct"])
    with pytest.raises(DicomError):
        rtstruct_to_mask(phantom["rtstruct"], ct, ["Spinal-Cord"])
    with pytest.raises(DicomError):
        seg_to_mask(phantom["seg"], ct, phantom["ct"], ["nope"])


def test_missing_slice_is_filled_and_reported(phantom, tmp_path, caplog):
    files = sorted(phantom["ct"].glob("*.dcm"))
    for f in files[:10] + files[11:]:                    # drop slice 10
        (tmp_path / f.name).write_bytes(f.read_bytes())
    full = sitk.GetArrayFromImage(read_ct_series(phantom["ct"]))
    with caplog.at_level(logging.WARNING):
        ct = read_ct_series(tmp_path)
    assert "1 missing slice(s)" in caplog.text
    assert ct.GetSize() == (96, 96, 40) and ct.GetSpacing()[2] == pytest.approx(3.0)
    arr = sitk.GetArrayFromImage(ct)
    assert np.array_equal(arr[:10], full[:10]) and np.array_equal(arr[11:], full[11:])
    assert np.allclose(arr[10], 0.5 * (full[9] + full[11]))


def test_segmentation_still_aligned_with_missing_slice(phantom, tmp_path):
    files = sorted(phantom["ct"].glob("*.dcm"))
    for f in files[:20] + files[21:]:                    # drop slice 20, through the middle of the lesion
        (tmp_path / f.name).write_bytes(f.read_bytes())
    ct = read_ct_series(tmp_path)
    m = sitk.GetArrayFromImage(seg_to_mask(phantom["seg"], ct, tmp_path, ["GTV-1"])).astype(bool)
    # the frame for slice 20 has no source CT file, so it is placed by position
    assert np.array_equal(m, phantom["lesion"])


@pytest.mark.parametrize("interp", ["linear", "bspline"])
@pytest.mark.parametrize("spacing", [1.0, (1.5, 1.5, 2.0)])
def test_resample_geometry_and_mask(phantom, interp, spacing):
    ct = read_ct_series(phantom["ct"])
    mask = rtstruct_to_mask(phantom["rtstruct"], ct, ["GTV-1"])
    img_r = resample_image(ct, spacing, interp)
    mask_r = resample_mask(mask, img_r)
    want = (spacing,) * 3 if np.isscalar(spacing) else spacing
    assert img_r.GetSpacing() == pytest.approx(want)
    assert img_r.GetDirection() == ct.GetDirection()
    ext_in = np.array(ct.GetSize()) * np.array(ct.GetSpacing())
    ext_out = np.array(img_r.GetSize()) * np.array(img_r.GetSpacing())
    assert np.all(np.abs(ext_in - ext_out) <= np.array(want))      # same field of view to one voxel
    assert set(np.unique(sitk.GetArrayFromImage(mask_r))) == {0, 1}  # nearest: no new labels
    vol_in = sitk.GetArrayFromImage(mask).sum() * np.prod(ct.GetSpacing())
    vol_out = sitk.GetArrayFromImage(mask_r).sum() * np.prod(want)
    assert vol_out == pytest.approx(vol_in, rel=0.05)


def test_grid_is_centred_and_ceiled(phantom):
    ct = read_ct_series(phantom["ct"])
    out = resample_image(ct, (1.0, 1.0, 1.0))
    n = np.ceil(np.array(ct.GetSize()) * np.array(ct.GetSpacing()))
    assert out.GetSize() == tuple(int(v) for v in n)

    def centre(im):
        return np.array(im.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in im.GetSize()]))

    assert centre(out) == pytest.approx(centre(ct), abs=1e-6)


def test_round_hu(phantom):
    ct = read_ct_series(phantom["ct"])
    arr = sitk.GetArrayFromImage(resample_image(ct, 1.3, "linear", round_hu=True))
    assert np.array_equal(arr, np.rint(arr))


def test_pad_value_outside_fov():
    img = sitk.GetImageFromArray(np.zeros((4, 4, 4), np.float32))
    img.SetSpacing((2, 2, 2))
    out = resample_image(img, 1.0, "linear", pad_value=-1024)
    assert sitk.GetArrayFromImage(out).min() >= -1024


def test_clip_hu():
    img = sitk.GetImageFromArray(np.array([[[-3000, 0, 5000]]], np.float32))
    arr = sitk.GetArrayFromImage(clip_hu(img, -1024, 3071))[0, 0]
    assert arr.tolist() == [-1024, 0, 3071]
    assert sitk.GetArrayFromImage(clip_hu(img, None, 100))[0, 0].tolist() == [-3000, 0, 100]


def test_convert_case_writes_outputs(phantom, tmp_path):
    cfg = PreprocessConfig(spacing=(1.2, 1.2, 1.2), image_interpolator="bspline", hu_clip=(-1024, 3071))
    paths = convert_case(phantom["ct"], tmp_path, cfg, seg=phantom["seg"])
    img, mask = sitk.ReadImage(str(paths["image"])), sitk.ReadImage(str(paths["mask"]))
    assert img.GetSpacing() == pytest.approx((1.2,) * 3) and img.GetSize() == mask.GetSize()
    assert sitk.GetArrayFromImage(img).max() <= 3071
    prov = json.loads(paths["provenance"].read_text())
    assert prov["mask_source"] == "SEG" and prov["resampled"]["spacing"] == pytest.approx([1.2] * 3)


def test_spacing_survey(phantom, tmp_path_factory):
    from ct_radiomics_preprocess.phantom import write_phantom
    other = tmp_path_factory.mktemp("other")
    write_phantom(other / "a", patient_id="B", spacing=(2.5, 0.7, 0.7), with_seg=False)
    rows = sp.survey(phantom["root"]) + sp.survey(other)
    assert len(rows) == 2
    by_pid = {r["patient_id"]: r for r in rows}
    assert by_pid["PHANTOM-001"]["slice_spacing_measured"] == pytest.approx(3.0)
    assert by_pid["B"]["pixel_spacing_x"] == pytest.approx(0.7)
    text = sp.summarize(rows)
    assert "series: 2" in text and "0.900 x  3.00" in text and "0.700 x  2.50" in text


def test_cli_convert_and_spacing(phantom, tmp_path, capsys):
    out = tmp_path / "case"
    main(["convert", "--ct", str(phantom["ct"]), "--rtstruct", str(phantom["rtstruct"]), "--out", str(out),
          "--spacing", "2", "--clip-min", "-1024"])
    assert (out / "image.nii.gz").exists() and (out / "mask.nii.gz").exists()
    csv_path = tmp_path / "s.csv"
    main(["spacing", str(phantom["root"]), "--csv", str(csv_path)])
    assert csv_path.read_text().count("\n") == 2
    assert "series: 1" in capsys.readouterr().out


def test_radiomics_extraction(phantom, tmp_path):
    pytest.importorskip("radiomics")
    from pathlib import Path
    from ct_radiomics_preprocess.features import extract_features
    params = Path(__file__).parents[1] / "configs" / "radiomics_ct.yaml"
    cfg = PreprocessConfig(spacing=(1.5, 1.5, 1.5), image_interpolator="linear")
    paths = convert_case(phantom["ct"], tmp_path, cfg, rtstruct=phantom["rtstruct"])
    feats = extract_features(paths["image"], paths["mask"], params)
    n_vox = int(sitk.GetArrayFromImage(sitk.ReadImage(str(paths["mask"]))).sum())
    assert feats["original_shape_VoxelVolume"] == pytest.approx(n_vox * 1.5**3)
    assert sum(k.startswith("original_") for k in feats) > 100
    # independent check of the same quantity with numpy: image and mask must line up
    img = sitk.GetArrayFromImage(sitk.ReadImage(str(paths["image"])))
    msk = sitk.GetArrayFromImage(sitk.ReadImage(str(paths["mask"]))).astype(bool)
    assert feats["original_firstorder_Mean"] == pytest.approx(img[msk].mean(), rel=1e-4)
