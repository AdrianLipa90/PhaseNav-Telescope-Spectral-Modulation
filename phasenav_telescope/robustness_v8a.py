from __future__ import annotations

import numpy as np

from .core import SpectralInputError
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs, radial_pair_defect
from .instrument import SpectrographProfile, simulate_instrument, spectral_lsf, temporal_response
from .unified_modulation import unified_operator_field

SCHEMA = "PHASENAV_TELESCOPE_HALF_DUALITY_ROBUSTNESS_V8A"
WIN_FRACTION_THRESHOLD = 0.80
RATIO_THRESHOLD = 1.0
FROZEN_SEEDS = (7, 31, 101, 211, 307)


def pair_ratio(field: np.ndarray) -> dict:
    cint = radial_pair_defect(field, interleaved_pairs())
    cshift = radial_pair_defect(field, shifted_nearest_pairs())
    if cshift <= 0:
        raise SpectralInputError("shifted-nearest defect must be positive")
    return {"interleaved": float(cint), "shifted_nearest": float(cshift), "ratio": float(cint / cshift), "win": bool(cint < cshift)}


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise SpectralInputError("robustness summary requires rows")
    ratios = np.asarray([float(r["ratio"]) for r in rows], dtype=np.float64)
    win_fraction = float(np.mean(ratios < RATIO_THRESHOLD))
    median_ratio = float(np.median(ratios))
    return {
        "n": int(ratios.size),
        "win_fraction": win_fraction,
        "median_ratio": median_ratio,
        "max_ratio": float(np.max(ratios)),
        "min_ratio": float(np.min(ratios)),
        "pass": bool(win_fraction >= WIN_FRACTION_THRESHOLD and median_ratio < RATIO_THRESHOLD),
    }


def frame_count_axis(frame_counts=(64, 96, 128, 192, 256), n_sources: int = 8) -> dict:
    rows=[]
    for n_frames in frame_counts:
        field=unified_operator_field(n_sources, int(n_frames))
        for source_index in range(n_sources):
            r=pair_ratio(field[source_index]); r.update({"n_frames":int(n_frames),"source_index":source_index}); rows.append(r)
    return {"axis":"frame_count","rows":rows,"summary":summarize(rows)}


def operator_perturbation_axis(n_sources: int = 8, n_frames: int = 128) -> dict:
    base={"duration_s":1.0,"magnetic_field_T":1e-9,"plasma_density_kg_m3":1.67e-21,"curvature_scale_m":1e9,"time_velocity":1.0}
    perturbations=(
        ("duration_s",0.8),("duration_s",1.2),
        ("magnetic_field_T",0.5e-9),("magnetic_field_T",2e-9),
        ("plasma_density_kg_m3",0.835e-21),("plasma_density_kg_m3",3.34e-21),
        ("curvature_scale_m",0.5e9),("curvature_scale_m",2e9),
        ("time_velocity",0.8),("time_velocity",1.2),
    )
    rows=[]
    for name,value in perturbations:
        kw=dict(base); kw[name]=value
        field=unified_operator_field(n_sources,n_frames,**kw)
        for source_index in range(n_sources):
            r=pair_ratio(field[source_index]); r.update({"parameter":name,"value":float(value),"source_index":source_index}); rows.append(r)
    return {"axis":"operator_perturbation","rows":rows,"summary":summarize(rows)}


def deterministic_instrument_axis(n_sources: int = 8, n_frames: int = 128) -> dict:
    field=unified_operator_field(n_sources,n_frames)
    rows=[]
    for lsf_sigma_px in (0.0,0.6,1.15,1.8,2.5):
        for temporal_memory in (0.0,0.16,0.35):
            for source_index in range(n_sources):
                amp=np.abs(field[source_index])
                post=temporal_response(amp[None,...],temporal_memory)[0]
                post=spectral_lsf(post,lsf_sigma_px)
                r=pair_ratio(post); r.update({"lsf_sigma_px":float(lsf_sigma_px),"temporal_memory":float(temporal_memory),"source_index":source_index}); rows.append(r)
    return {"axis":"deterministic_instrument_resolution","rows":rows,"summary":summarize(rows)}


def _profiles() -> dict[str,SpectrographProfile]:
    return {
        "ideal": SpectrographProfile(lsf_sigma_px=0.0,temporal_memory=0.0,wavelength_jitter_sigma_px=0.0,gain_drift_fraction=0.0,bad_pixel_fraction=0.0,read_noise_sigma=0.0,shot_noise_scale=0.0,correlated_noise=0.0),
        "baseline": SpectrographProfile(),
        "low_noise": SpectrographProfile(lsf_sigma_px=0.8,temporal_memory=0.08,wavelength_jitter_sigma_px=0.08,gain_drift_fraction=0.01,bad_pixel_fraction=0.0,read_noise_sigma=0.015,shot_noise_scale=0.025,correlated_noise=0.10),
        "stress": SpectrographProfile(lsf_sigma_px=2.0,temporal_memory=0.35,wavelength_jitter_sigma_px=0.35,gain_drift_fraction=0.05,bad_pixel_fraction=0.02,read_noise_sigma=0.06,shot_noise_scale=0.09,correlated_noise=0.40),
    }


def stochastic_instrument_axis(n_sources: int = 8, n_frames: int = 128, seeds=FROZEN_SEEDS) -> dict:
    field=unified_operator_field(n_sources,n_frames)
    rows=[]; per_profile={}
    for profile_name,profile in _profiles().items():
        profile_rows=[]
        for seed in seeds:
            for source_index in range(n_sources):
                observed,_=simulate_instrument(np.abs(field[source_index]),seed=int(seed)+1000*source_index,profile=profile)
                r=pair_ratio(observed); r.update({"profile":profile_name,"seed":int(seed),"source_index":source_index}); rows.append(r); profile_rows.append(r)
        per_profile[profile_name]=summarize(profile_rows)
    return {"axis":"stochastic_instrument","rows":rows,"per_profile":per_profile,"summary":summarize(rows)}


def stochastic_ablation_axis(n_sources: int = 8, n_frames: int = 128, seeds=FROZEN_SEEDS) -> dict:
    field=unified_operator_field(n_sources,n_frames)
    common={"lsf_sigma_px":1.15,"temporal_memory":0.16}
    profiles={
        "deterministic": SpectrographProfile(**common,wavelength_jitter_sigma_px=0.0,gain_drift_fraction=0.0,bad_pixel_fraction=0.0,read_noise_sigma=0.0,shot_noise_scale=0.0,correlated_noise=0.0),
        "jitter_only": SpectrographProfile(**common,wavelength_jitter_sigma_px=0.18,gain_drift_fraction=0.0,bad_pixel_fraction=0.0,read_noise_sigma=0.0,shot_noise_scale=0.0,correlated_noise=0.0),
        "gain_only": SpectrographProfile(**common,wavelength_jitter_sigma_px=0.0,gain_drift_fraction=0.025,bad_pixel_fraction=0.0,read_noise_sigma=0.0,shot_noise_scale=0.0,correlated_noise=0.0),
        "noise_uncorrelated": SpectrographProfile(**common,wavelength_jitter_sigma_px=0.0,gain_drift_fraction=0.0,bad_pixel_fraction=0.0,read_noise_sigma=0.035,shot_noise_scale=0.055,correlated_noise=0.0),
        "noise_correlated": SpectrographProfile(**common,wavelength_jitter_sigma_px=0.0,gain_drift_fraction=0.0,bad_pixel_fraction=0.0,read_noise_sigma=0.035,shot_noise_scale=0.055,correlated_noise=0.25),
        "noise_badpixels": SpectrographProfile(**common,wavelength_jitter_sigma_px=0.0,gain_drift_fraction=0.0,bad_pixel_fraction=0.004,read_noise_sigma=0.035,shot_noise_scale=0.055,correlated_noise=0.25),
        "full_baseline": SpectrographProfile(),
    }
    per_profile={}
    for profile_name,profile in profiles.items():
        profile_rows=[]
        for seed in seeds:
            for source_index in range(n_sources):
                observed,_=simulate_instrument(np.abs(field[source_index]),seed=int(seed)+1000*source_index,profile=profile)
                r=pair_ratio(observed); r.update({"profile":profile_name,"seed":int(seed),"source_index":source_index}); profile_rows.append(r)
        per_profile[profile_name]=summarize(profile_rows)
    noise_limited=(per_profile["jitter_only"]["pass"] and per_profile["gain_only"]["pass"] and not per_profile["noise_uncorrelated"]["pass"] and not per_profile["noise_correlated"]["pass"])
    return {"axis":"stochastic_ablation","per_profile":per_profile,"classification":"MODEL_NOISE_LIMITED" if noise_limited else "UNRESOLVED_STOCHASTIC_LIMITATION"}


def robustness_packet() -> dict:
    axes={
        "frame_count": frame_count_axis(),
        "operator_perturbation": operator_perturbation_axis(),
        "deterministic_instrument_resolution": deterministic_instrument_axis(),
        "stochastic_instrument": stochastic_instrument_axis(),
        "stochastic_ablation": stochastic_ablation_axis(),
    }
    deterministic_pass=all(axes[k]["summary"]["pass"] for k in ("frame_count","operator_perturbation","deterministic_instrument_resolution"))
    stochastic_pass=axes["stochastic_instrument"]["summary"]["pass"]
    return {
        "schema":SCHEMA,
        "status":"ROBUSTNESS_PASS" if deterministic_pass and stochastic_pass else "ROBUSTNESS_PARTIAL_PASS_NOISE_LIMITED",
        "promotion_status":"CANDIDATE_NOT_PROMOTED",
        "frozen_criteria":{"win_fraction_min":WIN_FRACTION_THRESHOLD,"median_ratio_max_exclusive":RATIO_THRESHOLD},
        "v7_shift_labels_used":False,
        "axes":axes,
        "claim_boundary":"The frozen interleaved pair geometry is robust in field-level and deterministic instrument tests but is not promoted unless the stochastic detector axis also passes. No V7 shift labels are evaluated in this packet.",
    }
