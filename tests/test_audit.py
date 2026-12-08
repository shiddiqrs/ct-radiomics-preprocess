import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from ct_radiomics_preprocess.dicom_io import read_ct_series, rtstruct_to_mask
from ct_radiomics_preprocess.icc import icc, koo_li_category
from ct_radiomics_preprocess.perturb import (
    PerturbConfig, adapt_mask, crop_to_mask, estimate_noise_sigma, perturbations, simulate_thick_slices, smooth_field,
)
from ct_radiomics_preprocess.shift import domain_probe

# Shrout & Fleiss (1979), Table 2: 6 targets rated by 4 judges
SF = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)


@pytest.mark.parametrize("form,expected", [("1,1", 0.17), ("2,1", 0.29), ("3,1", 0.71)])
def test_icc_matches_shrout_fleiss(form, expected):
    r, lo, hi = icc(SF, form)
    assert r == pytest.approx(expected, abs=0.005)
    assert lo < r < hi


def test_icc_edge_cases():
    Y = np.tile(np.arange(5.0)[:, None], (1, 3))        # perfect agreement
    assert icc(Y, "1,1")[0] == pytest.approx(1.0)
    assert np.isnan(icc(np.ones((5, 3)), "1,1")[0])     # no variance at all
    assert np.isnan(icc(np.ones((1, 3)), "2,1")[0])
    assert [koo_li_category(v) for v in (0.95, 0.8, 0.6, 0.2, np.nan)] == \
        ["excellent", "good", "moderate", "poor", "undefined"]


@pytest.fixture(scope="module")
def ct_mask(phantom):
    ct = read_ct_series(phantom["ct"])
    return ct, rtstruct_to_mask(phantom["rtstruct"], ct, ["GTV-1"])


def test_adapt_mask_volume_and_contour(ct_mask):
    _, mask = ct_mask
    n0 = int(sitk.GetArrayFromImage(mask).sum())
    for v in (-0.2, 0.1):
        assert int(sitk.GetArrayFromImage(adapt_mask(mask, v)).sum()) == round(n0 * (1 + v))
    grown = sitk.GetArrayFromImage(adapt_mask(mask, 0.1)).astype(bool)
    assert np.all(grown[sitk.GetArrayFromImage(mask).astype(bool)])      # growth keeps the original
    fld = smooth_field(sitk.GetArrayViewFromImage(mask).shape, mask.GetSpacing(), 3.0, 1.0,
                       np.random.default_rng(1))
    rnd = sitk.GetArrayFromImage(adapt_mask(mask, 0.0, fld)).astype(bool)
    orig = sitk.GetArrayFromImage(mask).astype(bool)
    assert rnd.sum() == n0
    assert 0.6 < (rnd & orig).sum() / (rnd | orig).sum() < 1.0


def test_perturbation_set(ct_mask):
    ct, mask = ct_mask
    cfg = PerturbConfig(n_chain=2, noise_sigma=10.0)
    out = list(perturbations(ct, mask, cfg))
    names = [c for c, *_ in out]
    fams = {f for _, f, *_ in out}
    assert names[0] == "base" and fams == {"base", "spacing", "rotation", "translation", "noise", "volume", "contour", "chain"}
    by = {c: (im, m) for c, _, im, m in out}
    assert by["spacing_2mm"][0].GetSpacing() == pytest.approx((2.0, 2.0, 2.0))
    v0 = int(sitk.GetArrayFromImage(by["base"][1]).sum())
    assert int(sitk.GetArrayFromImage(by["rotation_+10deg"][1]).sum()) == pytest.approx(v0, rel=0.05)
    o0 = np.array(by["base"][0].GetOrigin())
    o1 = np.array(by["translation_0.5vox"][0].GetOrigin())
    assert o1 - o0 == pytest.approx([0.5, 0.5, 0.5])
    a0 = sitk.GetArrayFromImage(by["base"][0])
    an = sitk.GetArrayFromImage(by["noise"][0])
    assert 3 < np.std(an - a0) < 15                                         # noise added before resampling


def test_noise_estimate():
    rng = np.random.default_rng(0)
    a = 40 + rng.normal(0, 12.0, (20, 64, 64))
    assert estimate_noise_sigma(sitk.GetImageFromArray(a.astype(np.float32))) == pytest.approx(12.0, rel=0.1)


def test_simulate_thick_slices(ct_mask):
    ct, mask = ct_mask
    c, m = crop_to_mask(ct, mask, 10)
    t, tm = simulate_thick_slices(c, m, 6.0)
    assert t.GetSpacing()[2] == pytest.approx(6.0)
    assert sitk.GetArrayFromImage(t).mean() == pytest.approx(sitk.GetArrayFromImage(c)[: 2 * t.GetSize()[2]].mean(), rel=1e-4)
    vol = lambda im: sitk.GetArrayFromImage(im).sum() * np.prod(im.GetSpacing())
    assert vol(tm) == pytest.approx(vol(m), rel=0.2)
    with pytest.raises(ValueError):
        simulate_thick_slices(c, m, 4.0)


def _toy(n, shift, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2 * n, 20))
    X[n:, :3] += shift
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])
    df["cohort"] = ["a"] * n + ["b"] * n
    df["case"] = list(range(n)) * 2
    df["meta_slice_spacing"] = [1.0] * n + [5.0] * n
    return df


def test_domain_probe_detects_shift_and_not_noise():
    hit = domain_probe(_toy(15, 2.0, 0), "cohort", "case", ["meta_slice_spacing"], n_perm=100)
    assert hit.auc > 0.9 and hit.perm_p < 0.05
    assert set(hit.drivers.head(3)["feature"]) == {"f0", "f1", "f2"}
    assert "meta_slice_spacing" not in set(hit.drivers["feature"])
    assert hit.spacing_corr.set_index("feature").loc["f0", "rho_meta_slice_spacing"] > 0.5
    null = domain_probe(_toy(15, 0.0, 1), "cohort", None, n_perm=100)
    assert null.perm_p > 0.05


@pytest.mark.radiomics
def test_audit_end_to_end(tmp_path):
    pytest.importorskip("radiomics")
    from pathlib import Path
    from ct_radiomics_preprocess.audit import AuditConfig, run_audit
    from ct_radiomics_preprocess.cli import main
    main(["make-phantom", "--out", str(tmp_path / "cases"), "--cases", "5", "--no-seg"])
    params = Path(__file__).parents[1] / "configs" / "radiomics_ct.yaml"
    cfg = AuditConfig(perturb=PerturbConfig(n_chain=3, spacings=(2.0,), rotations_deg=(10.0,)), n_perm=20)
    report = run_audit(tmp_path / "cases", params, tmp_path / "audit", cfg)
    html = report.read_text()
    assert "domain AUC" in html and "Strict shortlist" in html and "data:image/png;base64" in html
    t = pd.read_csv(tmp_path / "audit" / "icc.csv")
    assert set(t["family"]) == {"spacing", "rotation", "translation", "noise", "volume", "contour", "chain"}
    assert t["n_cases"].eq(5).all()
    # shape features ignore intensity noise entirely
    noise = t[(t["family"] == "noise") & t["feature"].str.contains("shape_")]
    assert noise["icc"].min() == pytest.approx(1.0)
