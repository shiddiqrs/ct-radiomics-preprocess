"""Synthetic CT phantom written as DICOM (CT series, RTSTRUCT, optional SEG).

Used by the tests and by ``ctprep make-phantom`` so the pipeline can be tried
without downloading anything. It is a cartoon: an elliptical body, two lung
cavities and a spherical "lesion" with a bit of texture. It says nothing about
real anatomy or real scanner behaviour.
"""
from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

CT_SOP = "1.2.840.10008.5.1.4.1.1.2"
RTSTRUCT_SOP = "1.2.840.10008.5.1.4.1.1.481.3"


def make_phantom_arrays(shape=(40, 96, 96), spacing=(3.0, 0.9, 0.9), seed=0, lesion_radius_mm=12.0, texture=25.0):
    """Return (hu, lesion_bool) as (z, y, x) arrays. Spacing is (z, y, x) in mm."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    sz, sy, sx = spacing
    z, y, x = np.meshgrid(
        (np.arange(nz) - nz / 2) * sz, (np.arange(ny) - ny / 2) * sy, (np.arange(nx) - nx / 2) * sx, indexing="ij"
    )
    hu = np.full(shape, -1000.0)
    body = (x / 38) ** 2 + (y / 28) ** 2 < 1
    body &= np.abs(z) < (nz / 2 - 2) * sz
    hu[body] = 40.0
    for cx in (-18.0, 18.0):
        lung = ((x - cx) / 12) ** 2 + (y / 18) ** 2 < 1
        hu[lung & body] = -800.0
    lesion = (x - 18.0) ** 2 + (y - 2.0) ** 2 + (z) ** 2 < lesion_radius_mm**2
    hu[lesion] = 30.0
    hu += rng.normal(0, 8.0, shape) * (hu > -900)
    hu[lesion] += texture * np.sin(x[lesion] / 3.0) * np.cos(y[lesion] / 3.0)
    return np.round(hu).astype(np.int16), lesion


def _base_ds(modality, sop_class, study_uid, series_uid, patient_id, frame_uid):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.PatientID = patient_id
    ds.PatientName = patient_id
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.FrameOfReferenceUID = frame_uid
    now = datetime.datetime(2020, 1, 1)
    ds.StudyDate = ds.SeriesDate = ds.ContentDate = now.strftime("%Y%m%d")
    ds.StudyTime = ds.SeriesTime = ds.ContentTime = "120000"
    ds.Manufacturer = "SYNTHETIC"
    return ds


def write_phantom(out_dir, patient_id="PHANTOM-001", shape=(40, 96, 96), spacing=(3.0, 0.9, 0.9),
                  with_seg=True, seed=0, lesion_radius_mm=12.0, texture=25.0):
    """Write ``out_dir/{CT,RTSTRUCT,SEG}`` and return the three paths (SEG may be None)."""
    out = Path(out_dir)
    hu, lesion = make_phantom_arrays(shape, spacing, seed, lesion_radius_mm, texture)
    nz, ny, nx = shape
    sz, sy, sx = spacing
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    origin = np.array([-nx / 2 * sx, -ny / 2 * sy, 0.0])
    ct_dir = out / "CT"
    ct_dir.mkdir(parents=True, exist_ok=True)
    sops = []
    for k in range(nz):
        ds = _base_ds("CT", CT_SOP, study, series, patient_id, frame)
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.InstanceNumber = k + 1
        ds.ImagePositionPatient = [float(origin[0]), float(origin[1]), float(k * sz)]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.Rows, ds.Columns = ny, nx
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = 0, 1
        ds.PixelData = hu[k].tobytes()
        ds["PixelData"].VR = "OW"
        ds.save_as(str(ct_dir / f"slice_{k:03d}.dcm"))
        sops.append(ds.SOPInstanceUID)

    # RTSTRUCT: one closed planar contour per lesion slice (marching along the mask boundary)
    rt_dir = out / "RTSTRUCT"
    rt_dir.mkdir(exist_ok=True)
    rt = _base_ds("RTSTRUCT", RTSTRUCT_SOP, study, generate_uid(), patient_id, frame)
    rt.StructureSetLabel = "PHANTOM"
    rt.StructureSetROISequence = [Dataset()]
    rt.StructureSetROISequence[0].ROINumber = 1
    rt.StructureSetROISequence[0].ROIName = "GTV-1"
    rt.StructureSetROISequence[0].ReferencedFrameOfReferenceUID = frame
    rt.StructureSetROISequence[0].ROIGenerationAlgorithm = "MANUAL"
    contours = []
    for k in range(nz):
        if not lesion[k].any():
            continue
        ys, xs = np.nonzero(lesion[k])
        cx, cy = xs.mean(), ys.mean()
        # radius of the digital disc on this slice, measured from the mask, then a polygon at that radius
        r = np.sqrt(lesion[k].sum() / np.pi) + 0.0
        ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        px = cx + r * np.cos(ang)
        py = cy + r * np.sin(ang)
        data = []
        for a, b in zip(px, py):
            data += [float(origin[0] + a * sx), float(origin[1] + b * sy), float(k * sz)]
        c = Dataset()
        c.ContourGeometricType = "CLOSED_PLANAR"
        c.NumberOfContourPoints = len(px)
        c.ContourData = data
        ref = Dataset()
        ref.ReferencedSOPClassUID = CT_SOP
        ref.ReferencedSOPInstanceUID = sops[k]
        c.ContourImageSequence = [ref]
        contours.append(c)
    roi = Dataset()
    roi.ReferencedROINumber = 1
    roi.ContourSequence = contours
    rt.ROIContourSequence = [roi]
    rt.save_as(str(rt_dir / "rtstruct.dcm"))

    seg_path = None
    if with_seg:
        seg_path = _write_seg(out / "SEG", ct_dir, lesion, study)
    return ct_dir, rt_dir, seg_path


def _write_seg(seg_dir: Path, ct_dir: Path, lesion: np.ndarray, study_uid: str):
    import highdicom as hd  # test-time dependency; imported lazily
    from highdicom.seg import SegmentationTypeValues

    seg_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(ct_dir.glob("*.dcm"))
    src = [pydicom.dcmread(str(f)) for f in files]
    desc = hd.seg.SegmentDescription(
        segment_number=1,
        segment_label="GTV-1",
        segmented_property_category=pydicom.sr.codedict.codes.SCT.MorphologicallyAbnormalStructure,
        segmented_property_type=pydicom.sr.codedict.codes.SCT.Neoplasm,
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.MANUAL,
    )
    seg = hd.seg.Segmentation(
        source_images=src,
        pixel_array=lesion.astype(np.uint8),
        segmentation_type=SegmentationTypeValues.BINARY,
        segment_descriptions=[desc],
        series_instance_uid=generate_uid(),
        series_number=300,
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer="SYNTHETIC",
        manufacturer_model_name="phantom",
        software_versions="0",
        device_serial_number="0",
    )
    p = seg_dir / "seg.dcm"
    seg.save_as(str(p))
    return seg_dir
