import numpy as np
import pytest
from phasenav_telescope import *
from phasenav_telescope.modulation import code_cross_correlation

def test_exact_t36_and_orthogonal_carriers():
    p=phase36_trajectories(2,96); c=phase36_modulation_codes(p,256)
    assert p.shape==(2,96,36) and c.shape==(2,96,256)
    g=code_cross_correlation(c); assert abs(g[0,1])<1e-12

def test_noiseless_two_source_recovery():
    t=overlapping_templates(256); a=np.array([1.0,0.06]); p=phase36_trajectories(2,96); c=phase36_modulation_codes(p,256)
    from phasenav_telescope.modulation import mix_coded_sources
    y=mix_coded_sources(t,a,c,modulation_depth=0.35)
    r=demodulate_coded_sources(y,c,modulation_depth=0.35,detrend_degree=None)
    ah=estimate_template_amplitudes(r,t,detrend_degree=None)
    assert np.max(np.abs(ah-a))<1e-10

def test_permutation_of_sources_is_recoverable():
    t=overlapping_templates(256); a=np.array([1.0,0.06]); p=phase36_trajectories(2,96); c=phase36_modulation_codes(p,256)
    from phasenav_telescope.modulation import mix_coded_sources
    y=mix_coded_sources(t,a,c,modulation_depth=0.35)
    r=demodulate_coded_sources(y,c[::-1],modulation_depth=0.35,detrend_degree=None)
    ah=estimate_template_amplitudes(r,t[::-1],detrend_degree=None)
    assert np.max(np.abs(ah-a[::-1]))<1e-10

def test_nan_fails_closed():
    p=phase36_trajectories(2,96); c=phase36_modulation_codes(p,256); y=np.zeros((96,256)); y[0,0]=np.nan
    with pytest.raises(SpectralInputError): demodulate_coded_sources(y,c)

def test_no_padding_below_144():
    p=phase36_trajectories(2,96)
    with pytest.raises(SpectralInputError): phase36_modulation_codes(p,128)

def test_synthetic_weak_source_mean_recovery():
    vals=[]
    for seed in range(20):
        y,t,a,c,_=make_coded_observation(seed=seed)
        r=demodulate_coded_sources(y,c); vals.append(estimate_template_amplitudes(r,t)[1])
    assert abs(float(np.mean(vals))-0.06)<0.025


def test_vector_scalar_demod_equivalence():
    y,t,a,c,_=make_coded_observation(seed=77)
    v=demodulate_coded_sources(y,c)
    s=demodulate_coded_sources_scalar(y,c)
    assert np.max(np.abs(v-s))<2e-15
