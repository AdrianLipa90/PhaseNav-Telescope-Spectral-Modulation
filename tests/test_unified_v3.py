import math
import numpy as np
import pytest
from phasenav_telescope.core import SpectralInputError
from phasenav_telescope.invariants import KAPPA_INFORMATION, intention_information_complex, zeta_riemann_complex
from phasenav_telescope.unified_modulation import unified_modulation_codes, unified_phase36_trajectories
from phasenav_telescope.modulation import code_cross_correlation, mix_coded_sources, demodulate_coded_sources, demodulate_coded_sources_scalar
from phasenav_telescope.synthetic import overlapping_templates
from phasenav_telescope.benchmark_v3 import code_orthogonality_gate, signature_null_gate


def test_kappa_information_is_canonical():
    assert KAPPA_INFORMATION == math.log(2.0)/(24.0*math.pi)
    assert abs(KAPPA_INFORMATION-0.009193150006360484)<1e-18


def test_intention_information_operator_has_kappa_modulus():
    ph=np.linspace(0,2*np.pi,36,endpoint=False)
    z=intention_information_complex(ph)
    assert np.max(np.abs(np.abs(z)-KAPPA_INFORMATION))<1e-15


def test_zeta_phase_preserved_complex():
    s=np.array([0.5+14j,0.5+20j])
    z=zeta_riemann_complex(s)
    assert np.iscomplexobj(z)
    assert np.any(np.abs(np.imag(z))>0)


def test_unified_t36_shape_and_finite():
    p=unified_phase36_trajectories(3,64)
    assert p.shape==(3,64,36)
    assert np.all(np.isfinite(p))
    assert np.all((p>=0)&(p<2*np.pi))


def test_structural_codes_are_not_forced_but_separable():
    c,_,_=unified_modulation_codes(4,192,256)
    corr=code_cross_correlation(c)
    off=np.abs(corr[~np.eye(4,dtype=bool)])
    assert off.max()<0.10
    assert off.max()>1e-6  # not artificially Gram-Schmidt orthogonalized


def test_exact_noiseless_demodulation_without_detrend():
    t=overlapping_templates(256)
    a=np.array([1.0,0.06])
    c,_,_=unified_modulation_codes(2,192,256)
    y=mix_coded_sources(t,a,c,modulation_depth=0.35)
    rec=demodulate_coded_sources(y,c,modulation_depth=0.35,detrend_degree=None)
    assert np.max(np.abs(rec-a[:,None]*t))<2e-12


def test_vector_scalar_equivalence_v3_codes():
    rng=np.random.default_rng(7)
    c,_,_=unified_modulation_codes(2,96,256)
    y=rng.normal(size=(96,256))
    v=demodulate_coded_sources(y,c,detrend_degree=2)
    s=demodulate_coded_sources_scalar(y,c,detrend_degree=2)
    assert np.max(np.abs(v-s))<2e-12


def test_operator_code_gate_passes():
    r=code_orthogonality_gate(n_sources=4,n_frames=192,n_bands=256)
    assert r['verdict']=='PASS_STRUCTURAL_CODE_GATE'


def test_small_null_signature_gate_passes():
    r=signature_null_gate(n_signal=24,n_null=24,n_frames=96)
    assert r['auc_known_code_vs_uncoded_null']>0.90
    assert r['verdict']=='PASS_NULL_SIGNATURE_GATE'


def test_fail_closed_short_spectrum():
    with pytest.raises(SpectralInputError):
        unified_modulation_codes(2,64,128)
