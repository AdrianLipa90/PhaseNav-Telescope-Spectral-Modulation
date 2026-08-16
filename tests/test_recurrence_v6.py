import numpy as np
from phasenav_telescope.recurrence_v6 import (
    lambda_kuramoto_state, epsilon_microstate, kuramoto_rhs,
    shift_decomposition, classify_recurrence, scan_recurrence,
)
from phasenav_telescope.unified_modulation import unified_modulation_codes


def test_lambda_kuramoto_shape_and_bounds():
    _,ph,_=unified_modulation_codes(2,64,192)
    st=lambda_kuramoto_state(ph[1])
    assert st['R'].shape==(64,)
    assert st['Psi'].shape==(64,)
    assert np.all((st['R']>=0)&(st['R']<=1+1e-12))
    assert np.all((st['Psi']>=0)&(st['Psi']<2*np.pi+1e-12))


def test_epsilon_microstate_finite():
    _,ph,_=unified_modulation_codes(2,64,192)
    st=epsilon_microstate(ph[1])
    assert st['phase_velocity'].shape==(64,36)
    assert st['winding'].shape==(64,36)
    assert st['omega'].shape==(36,)
    assert np.all(np.isfinite(st['phase_velocity']))


def test_kuramoto_rhs_finite():
    ph=np.linspace(0,2*np.pi,36,endpoint=False)
    om=np.linspace(1,2,36)
    rhs=kuramoto_rhs(ph,om,0.5)
    assert rhs.shape==(36,)
    assert np.all(np.isfinite(rhs))


def test_shift_zero_is_identity():
    c,ph,_=unified_modulation_codes(2,64,192)
    x=np.linspace(-1,1,192); t=-np.exp(-0.5*(x/0.12)**2)
    r=shift_decomposition(ph[1],c[1],t,0)
    for k in ('macro_R_distance','macro_Psi_distance','micro_phase_distance','micro_velocity_distance','winding_distance','preinstrument_code_distance','postinstrument_basis_distance'):
        assert abs(r[k])<1e-12


def test_recurrence_classifier_collective_case():
    row={'macro_R_distance':0.01,'macro_Psi_distance':0.02,'micro_phase_distance':0.4,'micro_velocity_distance':0.3,'winding_distance':0.5,'preinstrument_code_distance':0.4,'postinstrument_basis_distance':0.4}
    assert classify_recurrence(row).startswith('COLLECTIVE_LAMBDA_RECURRENCE')


def test_scan_schema_and_rows():
    out=scan_recurrence(n_frames=64,n_bands=192,max_shift=20)
    assert out['schema']=='PHASENAV_TELESCOPE_RECURRENCE_DECOMPOSITION_V6'
    assert len(out['rows'])==20
    assert 'minima_by_metric' in out



def test_receiver_quotient_exposes_shift19_polarity_reversal():
    from phasenav_telescope.recurrence_v6 import receiver_quotient_scan
    out=receiver_quotient_scan(n_frames=128,n_bands=256,max_shift=20)
    r=next(x for x in out['rows'] if x['shift']==19)
    assert r['polarity_relation']=='REVERSED'
    assert r['signed_residualized_correlation'] < -0.6


def test_positive_receiver_rejects_shift19_but_keeps_correct():
    from phasenav_telescope.recurrence_v6 import polarity_quotient_gate
    out=polarity_quotient_gate(calibration_seeds=range(1000,1040),evaluation_seeds=range(2000,2020))
    assert out['rows']['correct']['alert_rate'] >= 0.9
    assert out['rows']['shift_19']['alert_rate'] == 0.0
