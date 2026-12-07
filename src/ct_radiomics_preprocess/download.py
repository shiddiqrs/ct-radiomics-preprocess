"""Download NSCLC-Radiomics (Lung1) cases from the public TCIA NBIA REST API.

No login is needed for this collection. Please read TCIA's data usage policy
and the CC BY-NC 3.0 licence before using the data.
"""
from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import requests

log = logging.getLogger(__name__)

BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "NSCLC-Radiomics"


def list_series(patient_id: str, collection: str = COLLECTION) -> list[dict]:
    r = requests.get(
        f"{BASE}/getSeries",
        params={"Collection": collection, "PatientID": patient_id, "format": "json"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def download_series(series_uid: str, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    r = requests.get(f"{BASE}/getImage", params={"SeriesInstanceUID": series_uid}, timeout=600)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(dest)
        return len(z.namelist())


def download_patient(patient_id: str, out_dir: str | Path, modalities=("CT", "RTSTRUCT", "SEG")) -> Path:
    """Download one patient to ``out_dir/<patient_id>/<MODALITY>/``."""
    root = Path(out_dir) / patient_id
    series = [s for s in list_series(patient_id) if s["Modality"] in modalities]
    if not series:
        raise RuntimeError(f"no series found for {patient_id} in {COLLECTION}")
    for s in series:
        n = download_series(s["SeriesInstanceUID"], root / s["Modality"])
        log.info("%s %s: %d files", patient_id, s["Modality"], n)
    return root
