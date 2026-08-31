from pathlib import Path

import phasenav_telescope.public_rateints_runner_v25 as v25


FILENAME = "jw01366003001_04101_00001-seg002_nrs1_rateints.fits"
EXPECTED_URI = (
    "s3://stpubdata/jwst/public/jw01366/jw01366003001/"
    "jw01366003001_04101_00001-seg002_nrs1_rateints.fits"
)


def test_v25_sha256_file_is_exact(tmp_path):
    p = tmp_path / "sample.bin"
    p.write_bytes(b"PhaseNav-V25")
    assert v25.sha256_file(p) == "bcb0ca8b1f1f1796abbcb7eabfe840646b19a0da0d76cd67b4c9c9c98081b1b7"


def test_v25_local_runner_preserves_hash_aperture_and_receiver_result(tmp_path, monkeypatch):
    p = tmp_path / FILENAME
    p.write_bytes(b"synthetic-fits-placeholder")
    sentinel_contract = object()

    def fake_load(path, aperture_rows, **kwargs):
        assert Path(path) == p
        assert aperture_rows == (10, 15)
        assert kwargs["minimum_valid_fraction"] == 1.0
        return sentinel_contract

    def fake_trial(contract, amplitudes, **kwargs):
        assert contract is sentinel_contract
        assert amplitudes == [1.0, 0.06]
        assert kwargs["null_shift"] == 7
        return {"status": "INJECTION_RECOVERY_EXECUTED", "max_abs_recovery_error": 1e-13}

    monkeypatch.setattr(v25, "load_jwst_rateints_contract", fake_load)
    monkeypatch.setattr(v25, "injection_recovery_trial", fake_trial)
    result = v25.run_local_rateints_injection(p, (10, 15), [1.0, 0.06], null_shift=7)
    assert result["status"] == "LOCAL_RATEINTS_INJECTION_EXECUTED"
    assert result["aperture_rows"] == [10, 15]
    assert result["size_bytes"] == len(b"synthetic-fits-placeholder")
    assert len(result["sha256"]) == 64
    assert result["receiver_result"]["status"] == "INJECTION_RECOVERY_EXECUTED"


def test_v25_public_runner_uses_exact_v24_uri_and_explicit_origins(tmp_path, monkeypatch):
    destination = tmp_path / FILENAME

    def fake_download(filename, target):
        assert filename == FILENAME
        Path(target).write_bytes(b"public-object-placeholder")
        return {"status": "DOWNLOADED", "uri": EXPECTED_URI, "destination": str(target)}

    def fake_local(path, aperture_rows, amplitudes, **kwargs):
        assert Path(path) == destination
        assert aperture_rows == (2, 6)
        assert amplitudes == [1.0, 0.06]
        return {"status": "LOCAL_RATEINTS_INJECTION_EXECUTED", "filename": destination.name}

    monkeypatch.setattr(v25, "download_public_jwst_product", fake_download)
    monkeypatch.setattr(v25, "run_local_rateints_injection", fake_local)
    result = v25.run_public_rateints_injection(FILENAME, destination, (2, 6), [1.0, 0.06])
    assert result["source_uri"] == EXPECTED_URI
    assert result["observational_signal_origin"] == "PUBLIC_JWST_RATEINTS"
    assert result["injected_signal_origin"] == "SYNTHETIC_PHASE_NAV_CODE"
