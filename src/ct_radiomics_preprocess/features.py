"""PyRadiomics extraction driven by a YAML parameter file."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def extract_features(image_path: str | Path, mask_path: str | Path, params_yaml: str | Path, label: int = 1) -> dict[str, Any]:
    """Run PyRadiomics on one image/mask pair and return a flat dict.

    Diagnostic entries are prefixed ``diagnostics_``; feature values are
    converted to plain floats.
    """
    try:
        import radiomics
        from radiomics import featureextractor
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "PyRadiomics is not installed. See the README: pip install 'ct-radiomics-preprocess[radiomics]'"
        ) from e
    radiomics.setVerbosity(logging.ERROR)
    logging.getLogger("radiomics").setLevel(logging.ERROR)
    extractor = featureextractor.RadiomicsFeatureExtractor(str(params_yaml))
    result = extractor.execute(str(image_path), str(mask_path), label=label)
    out: dict[str, Any] = {}
    for k, v in result.items():
        if k.startswith("diagnostics_"):
            out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
        else:
            out[k] = float(v)
    return out


_EXTRACTORS: dict[str, Any] = {}


def get_extractor(params_yaml: str | Path):
    """One PyRadiomics extractor per parameter file and process."""
    key = str(params_yaml)
    if key not in _EXTRACTORS:
        import radiomics
        from radiomics import featureextractor
        radiomics.setVerbosity(logging.ERROR)
        logging.getLogger("radiomics").setLevel(logging.ERROR)
        _EXTRACTORS[key] = featureextractor.RadiomicsFeatureExtractor(key)
    return _EXTRACTORS[key]


def extract_from_images(params_yaml: str | Path, image, mask, label: int = 1) -> dict[str, float]:
    """Features only (no diagnostics) from in-memory SimpleITK images."""
    res = get_extractor(params_yaml).execute(image, mask, label=label)
    return {k: float(v) for k, v in res.items() if not k.startswith("diagnostics_")}
