import pytest

from ct_radiomics_preprocess.phantom import make_phantom_arrays, write_phantom


@pytest.fixture(scope="session")
def phantom(tmp_path_factory):
    d = tmp_path_factory.mktemp("phantom")
    ct, rt, seg = write_phantom(d, spacing=(3.0, 0.9, 0.9))
    _, lesion = make_phantom_arrays(spacing=(3.0, 0.9, 0.9))
    return {"root": d, "ct": ct, "rtstruct": rt, "seg": seg, "lesion": lesion}
