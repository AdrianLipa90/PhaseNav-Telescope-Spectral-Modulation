from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from .instrument import shift_rows_fractional

SCHEMA="PHASENAV_TELESCOPE_RECURSIVE_RESIDUAL_INPUT_V28"
GREMLIN_TARGET_SCHEMA="GREMLIN_RECURSIVE_RESIDUAL_DECOMPOSITION_V0_4"


def _sha_array(x:np.ndarray)->str:
    a=np.ascontiguousarray(np.asarray(x,dtype=np.float64))
    h=hashlib.sha256(); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _good_channels(mask:np.ndarray|None,shape:tuple[int,int])->np.ndarray:
    if mask is None:
        return np.ones(shape[1],dtype=bool)
    m=np.asarray(mask,dtype=bool)
    if m.shape==(shape[1],):
        return ~m
    if m.shape==shape:
        return ~np.any(m,axis=0)
    raise ValueError("bad_pixel_mask must have shape [bands] or [runs,bands]")


def build_recursive_residual_input_v28(
    observation:Sequence[Sequence[float]],
    baseline_model:Sequence[Sequence[float]],
    *,
    jitter_px:Sequence[float],
    gain:Sequence[float],
    bad_pixel_mask:Sequence[bool]|Sequence[Sequence[bool]]|None=None,
    source_prefix:str="TELESCOPE",
    max_abs_jitter_px:float=2.0,
)->dict[str,Any]:
    raw=np.asarray(observation,float)
    model=np.asarray(baseline_model,float)
    if raw.shape!=model.shape or raw.ndim!=2:
        raise ValueError("observation/baseline_model must be equal-shape [runs,bands]")
    if raw.shape[0]<8 or raw.shape[1]<64:
        raise ValueError("v28 requires >=8 runs and >=64 spectral bands")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(model)):
        raise ValueError("observation/baseline_model must be finite")

    jitter=np.asarray(jitter_px,float)
    g=np.asarray(gain,float)
    if jitter.shape!=(raw.shape[0],) or g.shape!=(raw.shape[0],):
        raise ValueError("jitter_px and gain must have one value per run")
    if not np.all(np.isfinite(jitter)) or not np.all(np.isfinite(g)) or np.any(g<=0.0):
        raise ValueError("invalid jitter/gain channel")
    if float(np.max(np.abs(jitter)))>float(max_abs_jitter_px):
        raise ValueError("jitter exceeds v28 exact-instrument gate")

    good=_good_channels(
        None if bad_pixel_mask is None else np.asarray(bad_pixel_mask,dtype=bool),
        raw.shape,
    )
    if int(np.sum(good))<64:
        raise ValueError("fewer than 64 universally good spectral channels")

    # Match the repository instrument order exactly:
    # baseline -> fractional spectral shift -> multiplicative gain.
    shifted_full=shift_rows_fractional(model,jitter)
    jitter_delta_full=shifted_full-model
    gain_delta_full=(g[:,None]-1.0)*shifted_full

    raw_good=raw[:,good]
    model_good=model[:,good]
    jitter_delta=jitter_delta_full[:,good]
    gain_delta=gain_delta_full[:,good]

    components={
        "wavelength_jitter_exact":jitter_delta,
        "gain_after_jitter":gain_delta,
    }
    metadata={
        "wavelength_jitter_exact":{
            "frozen_before_fit":True,
            "independent_of_target_fit":True,
            "source_type":"instrument_channel",
            "source_id":f"{source_prefix}:jitter_px",
            "null_policy":"run_permutation",
        },
        "gain_after_jitter":{
            "frozen_before_fit":True,
            "independent_of_target_fit":True,
            "source_type":"instrument_channel",
            "source_id":f"{source_prefix}:gain",
            "null_policy":"run_permutation",
        },
    }

    noiseless_forward=model_good+jitter_delta+gain_delta
    closure_residual=float(np.linalg.norm(noiseless_forward-(shifted_full*g[:,None])[:,good]))

    receipt={
        "schema":SCHEMA,
        "gremlin_target_schema":GREMLIN_TARGET_SCHEMA,
        "shape_before_mask":list(raw.shape),
        "shape_after_mask":list(raw_good.shape),
        "universally_good_channels":int(np.sum(good)),
        "max_abs_jitter_px":float(np.max(np.abs(jitter))),
        "max_abs_jitter_gate_px":float(max_abs_jitter_px),
        "instrument_order":"BASELINE_THEN_EXACT_FRACTIONAL_SHIFT_THEN_GAIN",
        "noiseless_forward_closure_residual":closure_residual,
        "commitments":{
            "raw_sha256":_sha_array(raw_good),
            "baseline_model_sha256":_sha_array(model_good),
            "jitter_delta_sha256":_sha_array(jitter_delta),
            "gain_delta_sha256":_sha_array(gain_delta),
            "good_channel_mask_sha256":hashlib.sha256(
                np.ascontiguousarray(good.astype(np.uint8)).tobytes()
            ).hexdigest(),
        },
        "recommended_gremlin_thresholds":{
            "min_holdout_gain":0.0005,
            "min_gain_over_individual_null":0.0003,
            "familywise_alpha":0.01,
            "null_count":255,
        },
        "firewalls":{
            "first_order_jitter_approximation":False,
            "exact_repo_shift_operator_used":True,
            "gain_jitter_interaction_included":True,
            "bad_channels":"UNIVERSAL_CHANNEL_EXCLUSION",
            "physical_interpretation":False,
            "astrophysical_promotion":False,
            "time_fluctuation_promotion":False,
        },
    }
    receipt["packet_sha256"]=hashlib.sha256(
        json.dumps(receipt,sort_keys=True,separators=(",",":")).encode()
    ).hexdigest()

    return {
        "raw_runs":raw_good,
        "initial_model_runs":model_good,
        "nuisance_components":components,
        "nuisance_metadata":metadata,
        "receipt":receipt,
    }


__all__=["SCHEMA","GREMLIN_TARGET_SCHEMA","build_recursive_residual_input_v28"]
