import math, json
import numpy as np
import pytest
from phasenav_telescope.invariants import KAPPA_INFORMATION
from phasenav_telescope.validation_v5 import ValidationSplit,V5Config,upper_tail_threshold,evaluate_threshold,phase_shift_null,time_reverse_null,source_permutation_null,geometry_preserving_sign_null
from phasenav_telescope.data_contracts import SpectralDataContract
from phasenav_telescope.reconstruction_v5 import estimate_dynamic_amplitudes_gls

def test_kappa_information_canonical(): assert KAPPA_INFORMATION == pytest.approx(math.log(2)/(24*math.pi),rel=0,abs=1e-16)
def test_split_disjoint(): ValidationSplit((1,2),(3,4),(5,6)).validate()
def test_split_overlap_fails():
    with pytest.raises(ValueError): ValidationSplit((1,2),(2,3),(4,5)).validate()
def test_threshold_upper_tail():
    x=np.arange(100.0); th=upper_tail_threshold(x,0.05); e=evaluate_threshold(x,th); assert e['alert_count']<=5
def test_null_transforms_shape_and_change():
    c=np.arange(2*16*8,dtype=float).reshape(2,16,8)
    for f in (phase_shift_null,time_reverse_null,source_permutation_null,geometry_preserving_sign_null):
        y=f(c); assert y.shape==c.shape; assert not np.array_equal(y,c)
def test_data_contract():
    c=SpectralDataContract(np.ones((20,144)),np.arange(144.0)); c.validate(); assert c.noise_model_status=='ESTIMATED'
def test_contract_rejects_nan():
    x=np.ones((20,144)); x[0,0]=np.nan
    with pytest.raises(ValueError): SpectralDataContract(x,np.arange(144.0)).validate()
def test_gls_exact_recovery():
    rng=np.random.default_rng(4); b=rng.normal(size=(2,40,144)); a=np.array([0.7,-0.2]); y=np.einsum('s,stb->tb',a,b); var=np.ones_like(y)
    got=estimate_dynamic_amplitudes_gls(y,b,var,detrend_degree=0); assert np.max(np.abs(got-a))<1e-10

from phasenav_telescope.validation_v5 import injection_recovery_curve
from phasenav_telescope.instrument import SpectrographProfile

def test_injection_recovery_zero_background():
    rng=np.random.default_rng(8); T,B=64,144; template=np.exp(-0.5*((np.arange(B)-70)/4)**2); code=rng.normal(size=(1,T,B)); code-=code.mean(axis=1,keepdims=True); code/=np.sqrt(np.mean(code*code,axis=1,keepdims=True))
    bg=np.zeros((T,B)); r=injection_recovery_curve(bg,template,code,[0.02,0.05],profile=SpectrographProfile(lsf_sigma_px=0,temporal_memory=0,read_noise_sigma=0,shot_noise_scale=0,correlated_noise=0,bad_pixel_fraction=0,wavelength_jitter_sigma_px=0,gain_drift_fraction=0),modulation_depth=.35)
    assert max(x['abs_error'] for x in r['rows'])<1e-10
