"""Canonical V19 JWST time-series extracted-spectrum adapter."""
from phasenav_telescope.jwst_x1dints_v19 import (
    DEFAULT_DO_NOT_USE_BIT,
    jwst_x1dints_table_contract,
    load_jwst_x1dints_contract,
)

__all__ = [
    "DEFAULT_DO_NOT_USE_BIT",
    "jwst_x1dints_table_contract",
    "load_jwst_x1dints_contract",
]
