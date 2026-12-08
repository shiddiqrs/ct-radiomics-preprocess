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
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
COLLECTION = "NSCLC-Radiomics"


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


_S = _session()


def list_series(patient_id: str, collection: str = COLLECTION) -> list[dict]:
    r = _S.get(
        f"{BASE}/getSeries",
        params={"Collection": collection, "PatientID": patient_id, "format": "json"},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def download_series(series_uid: str, dest: Path) -> int:
    """Download one series and unpack it into ``dest``. The files land in a
    ``.partial`` folder first, so an interrupted download is not mistaken for
    a complete one next time."""
    import shutil

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    r = _S.get(f"{BASE}/getImage", params={"SeriesInstanceUID": series_uid}, timeout=600)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        z.extractall(tmp)
        n = len(z.namelist())
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return n


def download_patient(patient_id: str, out_dir: str | Path, modalities=("CT", "RTSTRUCT", "SEG")) -> Path:
    """Download one patient to ``out_dir/<patient_id>/<MODALITY>/``."""
    root = Path(out_dir) / patient_id
    series = [s for s in list_series(patient_id) if s["Modality"] in modalities]
    if not series:
        raise RuntimeError(f"no series found for {patient_id} in {COLLECTION}")
    for s in series:
        dest = root / s["Modality"]
        if dest.exists() and any(dest.iterdir()):
            log.info("%s %s already present, skipped", patient_id, s["Modality"])
            continue
        n = download_series(s["SeriesInstanceUID"], root / s["Modality"])
        log.info("%s %s: %d files", patient_id, s["Modality"], n)
    return root
