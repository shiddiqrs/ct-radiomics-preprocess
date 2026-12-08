# ct-radiomics-preprocess

Before you build a model on radiomic features, it helps to know which of them you can trust. This tool takes a set of CT scans with tumour contours and asks three questions:

1. **Does the feature survive small, plausible changes?** It perturbs every scan (resampling, rotation, sub-voxel shifts, added noise, a slightly larger or smaller contour, a randomised contour) and measures agreement with an intraclass correlation coefficient. The approach follows Zwanenburg et al. (2019).
2. **Does it change with voxel size?** Resampling to other spacings is kept as its own test, because that is where differences between scanners and protocols usually come in.
3. **Can the features tell cohorts apart?** A cross-validated classifier tries to predict which cohort a sample came from (a "domain AUC"). If it can, the features carry acquisition information as well as biology.

`ctprep audit` runs all three and writes a single HTML file with tables and plain plots. The preprocessing it relies on (DICOM to NIfTI, resampling, PyRadiomics extraction) is available as separate commands.

![first part of an audit report on ten Lung1 cases](docs/report_overview.png)

## Example: ten NSCLC-Radiomics (Lung1) cases

This is a real run on public data, kept small so it finishes in about two minutes on an 8-core machine. It shows what the report looks like. It does not establish which features are robust in general.

- **Data.** LUNG1-001 to LUNG1-010 from TCIA, GTV-1 from the RTSTRUCT. All ten are 3 mm slices with about 0.977 mm pixels, so the input itself has no spacing spread. Tumour volumes range from about 12 to 360 mL.
- **Settings.** Defaults in `configs/radiomics_ct.yaml` (original image, bin width 25 HU, 107 features). Base grid 1 mm, linear interpolation. Every case got 18 conditions:
  - the base condition
  - resampling to 1.5 and 2 mm
  - rotation by -10 and +10 degrees
  - a 0.5 voxel grid shift
  - noise at the estimated noise SD
  - mask volume -10% and +10%
  - one randomised contour
  - 8 random chains of rotation, translation, noise, volume change and contour randomisation

  The full output is in [`docs/example-lung1/`](docs/example-lung1/), and the report can be opened directly: [`report.html`](docs/example-lung1/report.html).
- **Chained perturbations.** 83 of 107 features met the robustness criterion, a lower 95% CI bound of ICC(1,1) of at least 0.90. With n = 10 the intervals are wide, and the high number partly reflects how different these tumours are from each other in size.
- **Resampling.** This was the weakest family: median ICC 0.86 across features, against 0.96 to 1.00 for the other single perturbations. 27 features fell in the "poor" band.
- **Volume tracking.** Some features look perfect under the chained perturbations because they track voxel count. Two examples are GLDM and GLRLM GrayLevelNonUniformity: chain ICC 1.00, but ICC 0.27 and 0.28 across voxel spacings. The report flags this with a correlation against tumour volume, a trap described by Welch et al. (2019).
- **Strict shortlist.** 15 features were robust on the chain, also had a lower bound of 0.90 or more under resampling, and had |Spearman rho| below 0.8 with tumour volume. About half were first-order statistics. The rest were three shape features and four texture features that mostly measure grey-level spread. See [`shortlist_strict.csv`](docs/example-lung1/shortlist_strict.csv).
- **Acquisition-shift probe (simulated).** There is no second site in this example, so the second cohort is the same ten patients with slices averaged to 6 mm, then resampled to 1 mm like the originals. Cross-validation keeps both versions of a patient in the same fold. The domain AUC was 0.90, and the within-patient label-permutation p-value was 0.001 from 1000 permutations, the smallest value that test can give. So thick-slice acquisition left a mark that isotropic resampling did not remove. The strongest drivers were GLSZM small-zone features and GLCM informational correlation, some of the same features that were least stable under perturbation. This is a toy split. It is not evidence about any real pair of datasets.

![ICC per feature and perturbation family](docs/icc_heatmap.png)

![domain AUC and the features driving it](docs/shift_probe.png)

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/shiddiqrs/ct-radiomics-preprocess.git
cd ct-radiomics-preprocess
python -m venv .venv && source .venv/bin/activate
pip install -e ".[radiomics,dev]"
```

The `radiomics` extra installs PyRadiomics from a pinned commit of the upstream repository, which needs a C compiler and CMake. When this was set up (December 2026), PyRadiomics 3.1.0 on PyPI had wheels only up to Python 3.9, and its source package failed to build on Python 3.11 and 3.13 here. If `pip install pyradiomics` works for you, that is fine too.

## Running an audit

Folder layout: one folder per case with `CT/` and `RTSTRUCT/` or `SEG/` inside, which is what `ctprep download` produces.

```bash
# public data, no login; about 80-90 MB per patient
ctprep download LUNG1-001 LUNG1-002 LUNG1-003 LUNG1-004 LUNG1-005 \
                LUNG1-006 LUNG1-007 LUNG1-008 LUNG1-009 LUNG1-010 --out data/raw

ctprep audit --root data/raw --params configs/radiomics_ct.yaml --out out/audit --jobs 8
```

Or without downloading anything:

```bash
ctprep make-phantom --out /tmp/cases --cases 6
ctprep audit --root /tmp/cases --params configs/radiomics_ct.yaml --out /tmp/audit --jobs 4
```

The output folder contains `report.html` (self-contained, figures embedded), `icc.csv` (every feature x family with ICC, 95% CI and category), `shortlist_robust.csv`, `shortlist_strict.csv`, `perturbation_features.csv` (raw values, reusable with `--reuse`), the shift-probe tables, and `audit_config.json`.

Useful options:

| option | default | |
| --- | --- | --- |
| `--spacing` | `1.0` | base isotropic grid, mm |
| `--spacings` | `1.5,2.0` | other spacings for the resampling family |
| `--rotations` | `-10,10` | degrees about the slice normal, through the mask centroid |
| `--translation` | `0.5` | grid shift in voxels along each axis |
| `--noise-sigma` | estimated | Gaussian noise SD in HU; by default a rough per-image estimate |
| `--volumes` | `-0.1,0.1` | mask volume changes (distance-based dilation / erosion) |
| `--n-chain` | `8` | number of random combined perturbations |
| `--icc` | `1,1` | ICC form: `1,1`, `2,1` or `3,1` |
| `--robust-lower` | `0.90` | lower 95% CI bound needed to call a feature robust |
| `--simulate-thickness` | `6` | mm; builds the simulated thick-slice cohort (0 to skip) |
| `--shift-table` | | CSV of real two-cohort features instead of the simulated split |

To probe real cohorts directly, extract features for each (for example with `ctprep cohort`) and run:

```bash
ctprep shift --features site_a.csv site_b.csv --meta meta_slice_spacing
```

Each file is treated as one cohort. A two-cohort table with a `cohort` column works too (`--table`). Use `--group-col` if the same patient appears more than once.

## How the numbers are computed

**ICC.** Rows are patients and columns are the perturbed versions of each scan. The default is ICC(1,1) in Shrout & Fleiss notation: one-way random effects, single measurement. Zwanenburg et al. used the same form, and it fits because the perturbations applied to one patient are not the same "rater" as those applied to another. ICC(2,1) and ICC(3,1) are available. Confidence intervals use the F-based formulas in McGraw & Wong (1996). Bands follow Koo & Li (2016) on the point estimate: below 0.5 poor, 0.5 to 0.75 moderate, 0.75 to 0.9 good, 0.9 and above excellent. "Robust" uses the lower confidence bound (0.90 by default), as in Zwanenburg et al. The tests check the implementation against the worked example in Shrout & Fleiss (1979).

**Perturbation families.** Each single family is compared with the base condition. The chain ICC uses only the chained instances. Rotation turns image and mask together about the mask centroid. Translation moves the sampling grid by a fraction of a voxel. Noise is added to the native image before resampling. Volume changes and contour randomisation work on the signed distance map of the mask: voxels are added or removed in order of distance from the surface, so +10% means exactly 10% more voxels. The randomised contour adds a smooth random field (1 mm SD, 3 mm correlation length) to that distance and keeps the volume fixed. Zwanenburg et al. used supervoxels for contour randomisation, which this does not reproduce.

**Noise estimate.** This is the robust spread of differences between neighbouring voxels above -500 HU. It is crude, and real texture inflates it. Pass `--noise-sigma` if you know the noise level.

**Shift probe.** Standardised features feed an L2 logistic regression, with stratified (and, where needed, grouped) k-fold cross-validation, k ≤ 5. The domain AUC is computed from out-of-fold predictions. The p-value comes from refitting with shuffled cohort labels; with groups, the labels are shuffled within each group. Drivers are ranked by the absolute standardised coefficient of a model fitted on all samples, listed alongside each feature's univariate AUC. Spearman correlations with any spacing or thickness columns are reported as well. A low domain AUC does not prove cohorts are interchangeable. A high one tells you to look closer, not which features to drop.

## Preprocessing commands

| command | what it does |
| --- | --- |
| `ctprep download PID...` | fetch Lung1 patients from TCIA into `<out>/<PID>/{CT,RTSTRUCT,SEG}`, with retries |
| `ctprep convert` | one case: DICOM to NIfTI plus resampling |
| `ctprep extract` | PyRadiomics on an existing image/mask pair |
| `ctprep run` | `convert` and `extract` for one case |
| `ctprep cohort` | `run` over a folder of cases, one `features.csv` (with native spacing columns) |
| `ctprep spacing ROOT` | voxel spacing and slice-thickness report over every CT series under ROOT |
| `ctprep make-phantom` | synthetic DICOM CT with RTSTRUCT and SEG; `--cases N` for a small cohort |

Resampling options for `convert`, `run` and `cohort`: `--spacing`, `--interp linear|bspline` (masks always nearest neighbour), `--clip-min`, `--clip-max`, `--round-hu`, `--pad`, `--roi` (repeat to merge), `--ct-series`.

### Preprocessing details

- **Slice order** comes from `ImagePositionPatient` projected on the slice normal, not from file names or instance numbers.
- **Missing slices.** If a series has gaps that are whole multiples of the nominal spacing, the volume is put on the regular grid and the missing slices are filled by linear interpolation, with a warning. TCIA lists LUNG1-014, -021 and -085 as having missing slices. LUNG1-014 is the one tried here: 87 files, sixteen 6 mm gaps near one end, 103 slices on the grid. Gaps that are not whole multiples raise an error instead of guessing.
- **Target grid** follows the IBSI description: size is `ceil(n * s_in / s_out)` per axis and the new grid is centred on the old one. Voxels outside the original field of view get `--pad`.
- **Interpolation.** Linear is the conservative option. Cubic B-spline can overshoot at air/bone edges, which is why `--clip-min/--clip-max` act on the resampled image.
- **RTSTRUCT** contours are filled slice by slice in image index space, with pixel centres at integer coordinates and an even-odd rule, so an inner contour makes a hole. Contours that are not closed planar polygons or do not fall on a slice are skipped with a warning.
- **DICOM-SEG** frames are placed using the referenced source image UID when present, and by position otherwise. Segment numbers are not stable between patients in Lung1 (the GTV is segment 1 for one patient and 2 for another), and the clinical name (`GTV-1`) sits in `SegmentDescription` while `SegmentLabel` holds a generic term (`Neoplasm, Primary`). So `--roi` is matched against the number, label and description.
- **Mask resampling** with nearest neighbour keeps the mask binary, at the cost of a small change in volume. `provenance.json` records both volumes so you can see how large it is.
- The mask is the only thing converted. This does not do intensity normalisation, bias correction, or lung segmentation.


## Testing

`pytest` runs 28 tests on synthetic phantoms. Nothing is downloaded and no patient data is involved. They cover:

- ICC values against Shrout & Fleiss
- exact volume control in mask adaptation
- each perturbation family
- the thick-slice simulation
- the shift probe on toy data with and without a real shift
- a full `audit` on five phantom cases
- the preprocessing checks (geometry, slice order, RTSTRUCT and SEG against ground truth, missing slices, resampling)

The preprocessing was also run by hand on LUNG1-001 and LUNG1-002, where the RTSTRUCT rasterisation matched the dataset's own DICOM-SEG voxel for voxel, and on LUNG1-014, which has missing slices. The tests pass on Python 3.10, 3.11 and 3.12 from a clean environment. Python 3.13 was not checked.

`ci/ci.yml` is a GitHub Actions workflow for the same tests. It sits outside `.github/workflows/` because the token used to publish this repository could not push workflow files, so it has not run on GitHub yet. Copy it into `.github/workflows/` to switch it on.

## Limitations

- The Lung1 example is ten patients from one collection. The shift probe runs on a simulated split, not two real sites.
- Perturbations stand in for some sources of variation (positioning, noise, delineation). They do not replace test-retest scans, and the cut-offs (0.90, |rho| < 0.8) are choices, not standards.
- Only the original image is used by default. Filtered images (LoG, wavelet) can be switched on in the YAML file but were not part of the example.
- Axial CT with a regular slice grid only. Gantry tilt and multi-frame enhanced CT have not been tried.
- Robustness says nothing about whether a feature is useful for any clinical question.

## Citing and acknowledgements

If you use the Lung1 data, TCIA asks for these citations:

- Aerts HJWL, Wee L, Rios Velazquez E, Leijenaar RTH, Parmar C, Grossmann P, Carvalho S, Bussink J, Monshouwer R, Haibe-Kains B, Rietveld D, Hoebers F, Rietbergen MM, Leemans CR, Dekker A, Quackenbush J, Gillies RJ, Lambin P. (2014). *Data From NSCLC-Radiomics* (version 4) [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI
- Aerts HJWL, Velazquez ER, Leijenaar RTH, et al. Decoding tumour phenotype by noninvasive imaging using a quantitative radiomics approach. *Nature Communications* 5, 4006 (2014). https://doi.org/10.1038/ncomms5006
- Clark K, Vendt B, Smith K, et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. *Journal of Digital Imaging* 26(6), 1045-1057 (2013). https://doi.org/10.1007/s10278-013-9622-7

If you use the feature extraction:

- van Griethuysen JJM, Fedorov A, Parmar C, et al. Computational radiomics system to decode the radiographic phenotype. *Cancer Research* 77(21), e104-e107 (2017). https://doi.org/10.1158/0008-5472.CAN-17-0339

Methods and background cited above:

- Zwanenburg A, Leger S, Agolli L, et al. Assessing robustness of radiomic features by image perturbation. *Scientific Reports* 9, 614 (2019). https://doi.org/10.1038/s41598-018-36938-4
- Koo TK, Li MY. A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine* 15(2), 155-163 (2016). https://doi.org/10.1016/j.jcm.2016.02.012
- Shrout PE, Fleiss JL. Intraclass correlations: uses in assessing rater reliability. *Psychological Bulletin* 86(2), 420-428 (1979). https://doi.org/10.1037/0033-2909.86.2.420
- McGraw KO, Wong SP. Forming inferences about some intraclass correlation coefficients. *Psychological Methods* 1(1), 30-46 (1996). https://doi.org/10.1037/1082-989X.1.1.30
- Welch ML, McIntosh C, Haibe-Kains B, et al. Vulnerabilities of radiomic signature development: the need for safeguards. *Radiotherapy and Oncology* 130, 2-9 (2019). https://doi.org/10.1016/j.radonc.2018.10.027

- Zwanenburg A, Vallieres M, Abdalah MA, et al. The Image Biomarker Standardization Initiative: standardized quantitative radiomics for high-throughput image-based phenotyping. *Radiology* 295(2), 328-338 (2020). https://doi.org/10.1148/radiol.2020191145 (reference manual: https://ibsi.readthedocs.io)
- Mackin D, Fave X, Zhang L, et al. Measuring computed tomography scanner variability of radiomics features. *Investigative Radiology* 50(11), 757-765 (2015). https://doi.org/10.1097/RLI.0000000000000180
- Zhao B, Tan Y, Tsai WY, et al. Reproducibility of radiomics for deciphering tumor phenotype with imaging. *Scientific Reports* 6, 23428 (2016). https://doi.org/10.1038/srep23428
- Shafiq-ul-Hassan M, Zhang GG, Latifi K, et al. Intrinsic dependencies of CT radiomic features on voxel size and number of gray levels. *Medical Physics* 44(3), 1050-1062 (2017). https://doi.org/10.1002/mp.12123

## License

The code is MIT licensed (see `LICENSE`). Data are not included and keep their own terms (CC BY-NC 3.0 for NSCLC-Radiomics). The example output in `docs/example-lung1/` contains only derived summary statistics.
