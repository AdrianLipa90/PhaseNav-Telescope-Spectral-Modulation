from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

SCHEMA = "PHASENAV_TELESCOPE_RECURSIVE_RESIDUAL_INPUT_V27"
GREMLIN_SCHEMA = "GREMLIN_RECURSIVE_RESIDUAL_DECOMPOSITION_V0_3"


def _sha_array(x: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _good_channels(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones(shape[1], dtype=bool)
    m = np.asarray(mask, dtype=bool)
    if m.shape == (shape[1],):
        return ~m
    if m.shape == shape:
        return ~np.any(m, axis=0)
    raise ValueError("bad_pixel_mask must have shape [bands] or [runs,bands]")


def build_recursive_residual_input_v27(
    observation: Sequence[Sequence[float]],
    baseline_model: Sequence[Sequence[float]],
    *,
    jitter_px: Sequence[float],
    gain: Sequence[float],
    bad_pixel_mask: Sequence[bool] | Sequence[Sequence[bool]] | None = None,
    source_prefix: str = "TELESCOPE",
    max_linearized_jitter_px: float = 0.5,
) -> dict[str, Any]:
    raw = np.asarray(observation, float)
    model = np.asarray(baseline_model, float)
    if raw.shape != model.shape or raw.ndim != 2:
        raise ValueError("observation/baseline_model must be equal-shape [runs,bands]")
    if raw.shape[0] < 4 or raw.shape[1] < 64:
        raise ValueError("v27 requires >=4 runs and >=64 spectral bands")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(model)):
        raise ValueError("observation/baseline_model must be finite")

    jitter = np.asarray(jitter_px, float)
    g = np.asarray(gain, float)
    if jitter.shape != (raw.shape[0],) or g.shape != (raw.shape[0],):
        raise ValueError("jitter_px and gain must have one value per run")
    if not np.all(np.isfinite(jitter)) or not np.all(np.isfinite(g)) or np.any(g <= 0.0):
        raise ValueError("invalid jitter/gain channel")
    if float(np.max(np.abs(jitter))) > float(max_linearized_jitter_px):
        raise ValueError("jitter exceeds v27 first-order linearization gate")

    good = _good_channels(
        None if bad_pixel_mask is None else np.asarray(bad_pixel_mask, dtype=bool),
        raw.shape,
    )
    if int(np.sum(good)) < 64:
        raise ValueError("fewer than 64 universally good spectral channels")

    raw_good = raw[:, good]
    model_good = model[:, good]

    # First-order spectral shift: f(x-dx) = f(x) - dx f'(x) + O(dx^2).
    derivative = np.gradient(model_good, axis=1)
    gain_component = (g[:, None] - 1.0) * model_good
    jitter_component = -jitter[:, None] * derivative

    components = {
        "gain_drift": gain_component,
        "wavelength_jitter": jitter_component,
    }
    metadata = {
        "gain_drift": {
            "frozen_before_fit": True,
            "independent_of_target_fit": True,
            "source_type": "instrument_channel",
            "source_id": f"{source_prefix}:gain",
            "null_policy": "run_permutation",
        },
        "wavelength_jitter": {
            "frozen_before_fit": True,
            "independent_of_target_fit": True,
            "source_type": "instrument_channel",
            "source_id": f"{source_prefix}:jitter_px",
            "null_policy": "run_permutation",
        },
    }

    receipt = {
        "schema": SCHEMA,
        "gremlin_target_schema": GREMLIN_SCHEMA,
        "shape_before_mask": list(raw.shape),
        "shape_after_mask": list(raw_good.shape),
        "universally_good_channels": int(np.sum(good)),
        "max_abs_jitter_px": float(np.max(np.abs(jitter))),
        "max_linearized_jitter_px": float(max_linearized_jitter_px),
        "commitments": {
            "raw_sha256": _sha_array(raw_good),
            "baseline_model_sha256": _sha_array(model_good),
            "gain_component_sha256": _sha_array(gain_component),
            "jitter_component_sha256": _sha_array(jitter_component),
            "good_channel_mask_sha256": hashlib.sha256(
                np.ascontiguousarray(good.astype(np.uint8)).tobytes()
            ).hexdigest(),
        },
        "recommended_gremlin_thresholds": {
            "min_holdout_gain": 0.0005,
            "min_gain_over_null": 0.0003,
        },
        "firewalls": {
            "jitter_model": "FIRST_ORDER_ONLY",
            "jitter_above_gate": "FAIL_CLOSED",
            "bad_channels": "UNIVERSAL_CHANNEL_EXCLUSION",
            "physical_interpretation": False,
            "astrophysical_promotion": False,
            "time_fluctuation_promotion": False,
        },
    }
    receipt["packet_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    return {
        "raw_runs": raw_good,
        "initial_model_runs": model_good,
        "nuisance_components": components,
        "nuisance_metadata": metadata,
        "receipt": receipt,
    }


__all__ = ["SCHEMA", "GREMLIN_SCHEMA", "build_recursive_residual_input_v27"]
