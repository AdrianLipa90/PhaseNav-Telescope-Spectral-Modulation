from __future__ import annotations

from pathlib import Path
import re

JWST_PUBLIC_S3_PREFIX = "s3://stpubdata/jwst/public"
SCHEMA = "PHASENAV_TELESCOPE_JWST_PUBLIC_CLOUD_V24"
_OBS_RE = re.compile(r"^(jw)(\d{5})(\d+)$", re.IGNORECASE)
_FILENAME_RE = re.compile(r"^(jw\d{11})[_-].+\.fits$", re.IGNORECASE)


def parse_jwst_product_identity(filename: str) -> dict:
    """Parse the public-cloud program and observation identifier from a JWST FITS filename.

    The first filename token must be the canonical ``jw`` observation identifier
    used by MAST/AWS public JWST products. Paths are rejected; callers must pass a
    basename so cloud-key construction cannot silently traverse directories.
    """
    name = str(filename).strip()
    if not name or Path(name).name != name or "/" in name or "\\" in name:
        raise ValueError("filename must be a JWST FITS basename without path components")
    match = _FILENAME_RE.match(name)
    if match is None:
        raise ValueError("filename does not expose a canonical JWST observation identifier")
    observation_id = match.group(1).lower()
    obs_match = _OBS_RE.match(observation_id)
    if obs_match is None:
        raise ValueError("invalid JWST observation identifier")
    program = obs_match.group(2)
    return {
        "schema": SCHEMA,
        "filename": name,
        "program": program,
        "program_directory": f"jw{program}",
        "observation_id": observation_id,
    }


def jwst_public_s3_uri(filename: str) -> str:
    """Return the deterministic anonymous AWS Open Data URI for a JWST product."""
    identity = parse_jwst_product_identity(filename)
    return (
        f"{JWST_PUBLIC_S3_PREFIX}/"
        f"{identity['program_directory']}/"
        f"{identity['observation_id']}/"
        f"{identity['filename']}"
    )


def validate_public_jwst_s3_uri(uri: str) -> dict:
    """Validate and parse a URI produced by :func:`jwst_public_s3_uri`."""
    value = str(uri).strip()
    prefix = JWST_PUBLIC_S3_PREFIX + "/"
    if not value.startswith(prefix):
        raise ValueError("URI is outside the canonical JWST public S3 prefix")
    relative = value[len(prefix):]
    parts = relative.split("/")
    if len(parts) != 3 or any(not part for part in parts):
        raise ValueError("JWST public S3 URI must contain program/observation/filename")
    program_directory, observation_id, filename = parts
    identity = parse_jwst_product_identity(filename)
    if program_directory != identity["program_directory"]:
        raise ValueError("program directory disagrees with JWST filename")
    if observation_id.lower() != identity["observation_id"]:
        raise ValueError("observation directory disagrees with JWST filename")
    canonical = jwst_public_s3_uri(filename)
    if canonical != value:
        raise ValueError("JWST public S3 URI is not canonical")
    return {**identity, "uri": value}


def public_jwst_object_exists(filename: str) -> bool:
    """Check one public JWST object with anonymous s3fs access.

    This is an explicit network operation. Missing ``s3fs`` is reported loudly
    rather than being converted into a false object-missing result.
    """
    try:
        import s3fs
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("JWST public-cloud checks require optional s3fs") from exc
    uri = jwst_public_s3_uri(filename)
    fs = s3fs.S3FileSystem(anon=True)
    return bool(fs.exists(uri))


def download_public_jwst_product(filename: str, destination: str | Path) -> dict:
    """Download one public JWST product by exact filename using anonymous S3.

    The destination must name a file, not a directory. No wildcard or discovery
    behavior is performed; the exact canonical object is copied or the operation
    raises.
    """
    try:
        import s3fs
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("JWST public-cloud downloads require optional s3fs") from exc

    uri = jwst_public_s3_uri(filename)
    target = Path(destination)
    if target.exists() and target.is_dir():
        raise ValueError("destination must be a file path, not a directory")
    target.parent.mkdir(parents=True, exist_ok=True)

    fs = s3fs.S3FileSystem(anon=True)
    if not fs.exists(uri):
        raise FileNotFoundError(f"JWST public object does not exist: {uri}")
    fs.get(uri, str(target))
    if not target.is_file() or target.stat().st_size <= 0:
        raise RuntimeError("JWST public object download produced no file content")
    return {
        "schema": SCHEMA,
        "status": "DOWNLOADED",
        "uri": uri,
        "filename": str(filename),
        "destination": str(target),
        "size_bytes": int(target.stat().st_size),
        "anonymous_s3": True,
    }


__all__ = [
    "SCHEMA",
    "JWST_PUBLIC_S3_PREFIX",
    "parse_jwst_product_identity",
    "jwst_public_s3_uri",
    "validate_public_jwst_s3_uri",
    "public_jwst_object_exists",
    "download_public_jwst_product",
]
