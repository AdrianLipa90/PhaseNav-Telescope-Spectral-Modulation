import math
import numpy as np
from phasenav_telescope.invariants import KAPPA_INFORMATION
from phasenav_telescope.synthetic import overlapping_templates
from phasenav_telescope.unified_modulation import unified_modulation_codes
from phasenav_telescope.instrument import SpectrographProfile, calibrated_dynamic_basis, calibrated_templates, estimate_dynamic_amplitudes, simulate_instrument
from phasenav_telescope.modulation import mix_coded_sources
from phasenav_telescope.benchmark_v4 import instrument_gate

def test_kappa_remains_canonical_v4():
    assert KAPPA_INFORMATION == math.log(2.0)/(24.0*math.pi)

def test_calibrated_basis_shape():
    t=overlapping_templates(256); c,_,_=unified_modulation_codes(2,96,256)
    b=calibrated_dynamic_basis(t,c,0.35,SpectrographProfile())
    assert b.shape==(2,96,256) and np.all(np.isfinite(b))

def test_noiseless_instrument_forward_model_recovers_amplitudes():
    pr=SpectrographProfile(wavelength_jitter_sigma_px=0,gain_drift_fraction=0,bad_pixel_fraction=0,read_noise_sigma=0,shot_noise_scale=0,correlated_noise=0)
    t=overlapping_templates(256); a=np.array([1.0,0.06]); c,_,_=unified_modulation_codes(2,96,256)
    y=mix_coded_sources(t,a,c,modulation_depth=0.35)
    obs,meta=simulate_instrument(y,seed=1,profile=pr)
    b=calibrated_dynamic_basis(t,c,0.35,pr)
    ah=estimate_dynamic_amplitudes(obs,b,~meta['bad_pixel_mask'])
    assert np.max(np.abs(ah-a))<3e-3

def test_instrument_gate_small_passes():
    r=instrument_gate(seed=77,n_trials=80,n_null=80,n_frames=128)
    assert r['verdict']=='PASS_INSTRUMENT_AWARE_GATE'
