import pytest

from phasenav_telescope.jwst_public_cloud_v24 import (
    JWST_PUBLIC_S3_PREFIX,
    jwst_public_s3_uri,
    parse_jwst_product_identity,
    validate_public_jwst_s3_uri,
)


WASP39_RATEINTS = "jw01366003001_04101_00001-seg002_nrs1_rateints.fits"
EXPECTED_WASP39_URI = (
    "s3://stpubdata/jwst/public/jw01366/jw01366003001/"
    "jw01366003001_04101_00001-seg002_nrs1_rateints.fits"
)


def test_v24_exact_wasp39_public_uri():
    identity = parse_jwst_product_identity(WASP39_RATEINTS)
    assert identity["program"] == "01366"
    assert identity["program_directory"] == "jw01366"
    assert identity["observation_id"] == "jw01366003001"
    assert jwst_public_s3_uri(WASP39_RATEINTS) == EXPECTED_WASP39_URI
    assert validate_public_jwst_s3_uri(EXPECTED_WASP39_URI)["filename"] == WASP39_RATEINTS


def test_v24_rejects_path_components_and_non_jwst_names():
    with pytest.raises(ValueError):
        parse_jwst_product_identity("../" + WASP39_RATEINTS)
    with pytest.raises(ValueError):
        parse_jwst_product_identity("random_rateints.fits")


def test_v24_rejects_program_or_observation_directory_mismatch():
    wrong_program = EXPECTED_WASP39_URI.replace("/jw01366/", "/jw01367/")
    with pytest.raises(ValueError):
        validate_public_jwst_s3_uri(wrong_program)
    wrong_obs = EXPECTED_WASP39_URI.replace("/jw01366003001/", "/jw01366003002/")
    with pytest.raises(ValueError):
        validate_public_jwst_s3_uri(wrong_obs)


def test_v24_rejects_noncanonical_cloud_prefix():
    wrong = EXPECTED_WASP39_URI.replace(JWST_PUBLIC_S3_PREFIX, "s3://other-bucket/jwst/public")
    with pytest.raises(ValueError):
        validate_public_jwst_s3_uri(wrong)
