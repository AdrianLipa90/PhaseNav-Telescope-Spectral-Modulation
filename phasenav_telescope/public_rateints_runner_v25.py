from __future__ import annotations

import hashlib
from pathlib import Path

from .jwst_public_cloud_v24 import download_public_jwst_product, jwst_public_s3_uri
from .jwst_rateints_v21 import load_jwst_rateints_contract
from .real_background_injection_v20 import injection_recovery_trial

SCHEMA = "PHASENAV_TELESCOPE_PUBLIC_RATEINTS_RUNNER_V25"


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    h = hashlib.sha256()
    with p.open("rb") as stream:
        while True:
            block = stream.read(int(chunk_size))
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def run_local_rateints_injection(
    path: str | Path,
    aperture_rows,
    amplitudes,
    *,
    spectral_coordinate=None,
    modulation_depth: float = 0.35,
    nuisance_degree: int = 2,
    null_shift: int | None = None,
    minimum_valid_fraction: float = 1.0,
) -> dict:
    """Execute V21 -> V20 on one already-local JWST rateints product."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    contract = load_jwst_rateints_contract(
        p,
        aperture_rows,
        spectral_coordinate=spectral_coordinate,
        minimum_valid_fraction=float(minimum_valid_fraction),
    )
    result = injection_recovery_trial(
        contract,
        amplitudes,
        modulation_depth=float(modulation_depth),
        nuisance_degree=int(nuisance_degree),
        null_shift=null_shift,
    )
    return {
        "schema": SCHEMA,
        "status": "LOCAL_RATEINTS_INJECTION_EXECUTED",
        "path": str(p),
        "filename": p.name,
        "sha256": sha256_file(p),
        "size_bytes": int(p.stat().st_size),
        "aperture_rows": [int(aperture_rows[0]), int(aperture_rows[1])],
        "minimum_valid_fraction": float(minimum_valid_fraction),
        "receiver_result": result,
    }


def run_public_rateints_injection(
    filename: str,
    destination: str | Path,
    aperture_rows,
    amplitudes,
    *,
    spectral_coordinate=None,
    modulation_depth: float = 0.35,
    nuisance_degree: int = 2,
    null_shift: int | None = None,
    minimum_valid_fraction: float = 1.0,
) -> dict:
    """Download one exact public JWST product, hash it, and execute V21 -> V20.

    The source filename resolves through V24 to a single canonical anonymous S3
    object. The downloaded bytes are retained at ``destination``; V25 never
    deletes observational input automatically.
    """
    uri = jwst_public_s3_uri(filename)
    download = download_public_jwst_product(filename, destination)
    local = run_local_rateints_injection(
        destination,
        aperture_rows,
        amplitudes,
        spectral_coordinate=spectral_coordinate,
        modulation_depth=float(modulation_depth),
        nuisance_degree=int(nuisance_degree),
        null_shift=null_shift,
        minimum_valid_fraction=float(minimum_valid_fraction),
    )
    if local["filename"] != Path(destination).name:
        raise RuntimeError("download destination identity changed unexpectedly")
    return {
        "schema": SCHEMA,
        "status": "PUBLIC_JWST_RATEINTS_INJECTION_EXECUTED",
        "source_uri": uri,
        "download": download,
        "local_execution": local,
        "observational_signal_origin": "PUBLIC_JWST_RATEINTS",
        "injected_signal_origin": "SYNTHETIC_PHASE_NAV_CODE",
    }


__all__ = [
    "SCHEMA",
    "sha256_file",
    "run_local_rateints_injection",
    "run_public_rateints_injection",
]
