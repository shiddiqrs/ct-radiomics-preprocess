# ct-radiomics-preprocess

A small command-line pipeline that takes lung CT from DICOM to radiomics features in a way you can rerun and inspect:

1. DICOM CT + RTSTRUCT (or DICOM-SEG) to NIfTI image and mask
2. resampling to a chosen voxel spacing (image: linear or cubic B-spline, mask: nearest neighbour), with optional HU clipping
3. PyRadiomics feature extraction from a YAML parameter file
4. a separate report of voxel spacing and slice thickness across a cohort

It was written around NSCLC-Radiomics (the "Lung1" collection on TCIA) but nothing in it is specific to that collection.

## Why it exists

Voxel size and slice thickness change radiomic feature values, and different scanners and protocols produce different voxel sizes. The IBSI recommends interpolating to isotropic voxels before computing texture features, so images from different cohorts can be compared (Zwanenburg et al., 2020; IBSI reference manual, "Image processing"). Several studies have looked at how CT feature values move with the scanner (Mackin et al., 2015), with reconstruction settings including slice thickness and kernel in same-day repeat lung scans (Zhao et al., 2016), and with slice thickness and pixel size in phantom scans (Shafiq-ul-Hassan et al., 2017). Before pooling several datasets it is worth looking at how their spacings differ, which is what `ctprep spacing` is for. Resampling does not remove all acquisition effects. It only puts the voxel grid on common ground.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/shiddiqrs/ct-radiomics-preprocess.git
cd ct-radiomics-preprocess
python -m venv .venv && source .venv/bin/activate
pip install -e ".[radiomics,plot,dev]"
```

The `radiomics` extra installs PyRadiomics from a pinned commit of the upstream repository, and compiling it needs a C compiler and CMake. That is deliberate. When this was set up (December 2026), PyRadiomics 3.1.0 on PyPI had wheels only up to Python 3.9, and building its source package failed on Python 3.11 and 3.13. If `pip install pyradiomics` works in your environment you can skip the extra. Without PyRadiomics you can still run everything except feature extraction.

## Try it without any data

`ctprep make-phantom` writes a synthetic CT (an ellipse with two "lungs" and a spherical lesion, 0.9 x 0.9 x 3.0 mm voxels) with an RTSTRUCT and a DICOM-SEG for the lesion. It has no anatomy worth the name. It exists so the pipeline and the tests have something to run on.

```bash
ctprep make-phantom --out /tmp/phantom
ctprep run --ct /tmp/phantom/CT --seg /tmp/phantom/SEG --case phantom \
    --params configs/radiomics_ct.yaml --out /tmp/out --spacing 1.5
```

## Lung1 example

NSCLC-Radiomics is public and needs no login. The images are CC BY-NC 3.0, so check that your use is non-commercial, and read the [TCIA data usage policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).

```bash
# 1. download two patients (CT + RTSTRUCT + SEG, roughly 80 to 90 MB each) via the TCIA NBIA REST API
ctprep download LUNG1-001 LUNG1-002 --out data/raw

# 2. spacing report for what you have
ctprep spacing data/raw --csv out/spacing.csv --plot out/spacing.png

# 3. convert, resample to 1 mm isotropic, extract features for every case under data/raw
ctprep cohort --root data/raw --params configs/radiomics_ct.yaml --out out/features_1mm \
    --spacing 1 --interp bspline --clip-min -1024 --clip-max 3071 --round-hu
```

`data/` and `out/` are in `.gitignore`. Please keep imaging data out of git.

Per case you get `image_native.nii.gz`, `mask_native.nii.gz` (the CT grid), `image.nii.gz`, `mask.nii.gz` (resampled), and a `provenance.json` with the settings, versions, and mask volume before and after resampling. The cohort command also writes one `features.csv`.

## Commands

| command | what it does |
| --- | --- |
| `ctprep download PID...` | fetch Lung1 patients from TCIA into `<out>/<PID>/{CT,RTSTRUCT,SEG}` |
| `ctprep convert` | one case: DICOM to NIfTI plus resampling, no features |
| `ctprep extract` | PyRadiomics on an existing image/mask pair |
| `ctprep run` | `convert` and `extract` for one case |
| `ctprep cohort` | `run` over `<root>/<case>/{CT,RTSTRUCT,SEG}`; failed cases are logged and skipped |
| `ctprep spacing ROOT` | spacing and slice-thickness table and summary for every CT series under ROOT |
| `ctprep make-phantom` | write the synthetic phantom |

Preprocessing options (shared by `convert`, `run`, `cohort`):

| option | default | meaning |
| --- | --- | --- |
| `--spacing` | `1` | target spacing in mm; one value, or `x,y,z` |
| `--interp` | `linear` | image interpolation, `linear` or `bspline`. Masks always use nearest neighbour |
| `--clip-min`, `--clip-max` | none | clip HU after resampling |
| `--round-hu` | off | round resampled values to integers |
| `--pad` | `-1024` | value for voxels outside the original field of view |
| `--roi` | `GTV-1` | RTSTRUCT ROI name or SEG segment label, description or number. Repeat to merge several |
| `--ct-series` | none | SeriesInstanceUID, when a folder holds more than one CT series |

Features are controlled by `configs/radiomics_ct.yaml` (bin width 25 HU, all seven classes on the original image). PyRadiomics' own resampling is switched off there because the images arrive already resampled. Edit the file, or pass your own with `--params`.

## What the code does, and a few choices worth knowing

- **Slice order** comes from `ImagePositionPatient` projected on the slice normal, not from file names or instance numbers.
- **Missing slices.** If a series has gaps that are whole multiples of the nominal spacing, the volume is put on the regular grid and the missing slices are filled by linear interpolation, with a warning. TCIA lists LUNG1-014, -021 and -085 as having missing slices. LUNG1-014 is the one tried here: 87 files, sixteen 6 mm gaps near one end, 103 slices on the grid. Gaps that are not whole multiples raise an error instead of guessing.
- **Target grid** follows the IBSI description: size is `ceil(n * s_in / s_out)` per axis and the new grid is centred on the old one. Voxels outside the original field of view get `--pad`.
- **Interpolation.** Linear is the conservative option. Cubic B-spline can overshoot at air/bone edges, which is why `--clip-min/--clip-max` act on the resampled image.
- **RTSTRUCT** contours are filled slice by slice in image index space, with pixel centres at integer coordinates and an even-odd rule, so an inner contour makes a hole. Contours that are not closed planar polygons or do not fall on a slice are skipped with a warning.
- **DICOM-SEG** frames are placed using the referenced source image UID when present, and by position otherwise. Segment numbers are not stable between patients in Lung1 (the GTV is segment 1 for one patient and 2 for another), and the clinical name (`GTV-1`) sits in `SegmentDescription` while `SegmentLabel` holds a generic term (`Neoplasm, Primary`). So `--roi` is matched against the number, label and description.
- **Mask resampling** with nearest neighbour keeps the mask binary, at the cost of a small change in volume. `provenance.json` records both volumes so you can see how large it is.
- The mask is the only thing converted. This does not do intensity normalisation, bias correction, or lung segmentation.

## What was tested, and on what

I ran the pipeline end to end on real public data and also test it automatically on the synthetic phantom.

**Real data (run by hand, not in CI):**

- Downloaded LUNG1-001 and LUNG1-002 with `ctprep download` (CT, RTSTRUCT and SEG, NSCLC-Radiomics version 4) from the TCIA API, and LUNG1-014 (CT and RTSTRUCT) for the missing-slice case.
- `ctprep cohort` ran on the first two patients with 1 mm isotropic spacing, using both the RTSTRUCT and the SEG as the mask source, with the B-spline and linear options. Each run produced 130 columns per case (107 `original_*` features plus diagnostics).
- The GTV mask rasterised from the RTSTRUCT was identical, voxel for voxel, to the mask from the dataset's own DICOM-SEG for both patients (54,639 and 125,531 voxels, IoU 1.0). This only checks the geometry and contour filling against TCIA's own conversion. It does not say anything about segmentation quality.
- Resampled GTV volume differed from the native one by -0.2% and -0.4% for those two patients.
- `ctprep spacing` on the two patients reports 0.977 x 0.977 mm in plane and 3.0 mm slices for both, so it shows no spread. A cohort with mixed protocols would be needed to see one, and I have not run one.
- I did not run the full 422-patient collection.

**Synthetic phantom (automated):** 18 pytest tests cover geometry and slice ordering, RTSTRUCT and SEG against ground truth, a dropped slice, resampling (extent, centring, binary masks, padding, rounding), clipping, the spacing report, the CLI, and PyRadiomics output (shape volume equals mask voxels times voxel volume; first-order mean agrees with a direct numpy calculation on the same image and mask). The SEG object in the phantom is written with [highdicom](https://github.com/ImagingDataCommons/highdicom), a separate implementation from the reader here.

```bash
pytest
```

The same tests were also run from a clean virtual environment on Python 3.10, 3.11 and 3.12 (`pip install -e ".[radiomics,plot,dev]"` then `pytest`). Python 3.13 was not verified.

### Continuous integration

`ci/ci.yml` is a GitHub Actions workflow that does the install, `pytest` on the synthetic phantom, and a CLI smoke run on Python 3.10 to 3.12. It lives outside `.github/workflows/` only because the token used to create this repository could not push workflow files. Copy it to `.github/workflows/ci.yml` to switch it on. It has not run on GitHub yet.

## Limitations

- Lung1 is not a multi-site dataset in the way the motivation above is about. It is a convenient public example.
- Only axial CT with a regular slice grid (or missing whole slices) is supported. Gantry-tilted acquisitions, multi-frame enhanced CT, and compressed transfer syntaxes beyond what GDCM reads through SimpleITK have not been tried.
- RTSTRUCT handling assumes planar contours that lie on slice positions.
- No attempt is made to reproduce any particular published radiomics pipeline.

## Citing and acknowledgements

If you use the Lung1 data, TCIA asks for these citations:

- Aerts HJWL, Wee L, Rios Velazquez E, Leijenaar RTH, Parmar C, Grossmann P, Carvalho S, Bussink J, Monshouwer R, Haibe-Kains B, Rietveld D, Hoebers F, Rietbergen MM, Leemans CR, Dekker A, Quackenbush J, Gillies RJ, Lambin P. (2014). *Data From NSCLC-Radiomics* (version 4) [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI
- Aerts HJWL, Velazquez ER, Leijenaar RTH, et al. Decoding tumour phenotype by noninvasive imaging using a quantitative radiomics approach. *Nature Communications* 5, 4006 (2014). https://doi.org/10.1038/ncomms5006
- Clark K, Vendt B, Smith K, et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. *Journal of Digital Imaging* 26(6), 1045-1057 (2013). https://doi.org/10.1007/s10278-013-9622-7

If you use the feature extraction:

- van Griethuysen JJM, Fedorov A, Parmar C, et al. Computational radiomics system to decode the radiographic phenotype. *Cancer Research* 77(21), e104-e107 (2017). https://doi.org/10.1158/0008-5472.CAN-17-0339

Background cited above:

- Zwanenburg A, Vallieres M, Abdalah MA, et al. The Image Biomarker Standardization Initiative: standardized quantitative radiomics for high-throughput image-based phenotyping. *Radiology* 295(2), 328-338 (2020). https://doi.org/10.1148/radiol.2020191145 (reference manual: https://ibsi.readthedocs.io)
- Mackin D, Fave X, Zhang L, et al. Measuring computed tomography scanner variability of radiomics features. *Investigative Radiology* 50(11), 757-765 (2015). https://doi.org/10.1097/RLI.0000000000000180
- Zhao B, Tan Y, Tsai WY, et al. Reproducibility of radiomics for deciphering tumor phenotype with imaging. *Scientific Reports* 6, 23428 (2016). https://doi.org/10.1038/srep23428
- Shafiq-ul-Hassan M, Zhang GG, Latifi K, et al. Intrinsic dependencies of CT radiomic features on voxel size and number of gray levels. *Medical Physics* 44(3), 1050-1062 (2017). https://doi.org/10.1002/mp.12123

## License

The code is MIT licensed (see `LICENSE`). The data are not part of this repository and have their own terms (CC BY-NC 3.0 for NSCLC-Radiomics).
