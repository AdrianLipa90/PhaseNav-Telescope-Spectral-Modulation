from __future__ import annotations
import numpy as np

from .core import T36, SpectralInputError, continuum_remove
from .invariants import (
    KAPPA_INFORMATION, SCHUMANN_HZ, soul_invariant_phase, zeta_riemann_complex,
    time_fluid_envelope, lambda_plasma_weight, intention_information_complex,
    schumann_harmonic_field,
)
from .modulation import gaussian_phase_windows
from .instrument import SpectrographProfile, calibrated_dynamic_basis
from .recurrence_v6 import lambda_kuramoto_state, circular_distance
from .synthetic import overlapping_templates

_EPS=np.finfo(np.float64).eps
_TWOPI=2.0*np.pi


def _unit_complex_distance(a:np.ndarray,b:np.ndarray)->float:
    aa=np.angle(np.asarray(a,dtype=np.complex128)); bb=np.angle(np.asarray(b,dtype=np.complex128))
    return float(np.mean(circular_distance(aa,bb))/np.pi)


def _relative_distance(a:np.ndarray,b:np.ndarray)->float:
    aa=np.asarray(a); bb=np.asarray(b)
    den=max(float(np.linalg.norm(aa)),float(np.linalg.norm(bb)),64*_EPS)
    return float(np.linalg.norm(aa-bb)/den)


def _signed_corr(a:np.ndarray,b:np.ndarray)->float:
    aa=np.asarray(a,dtype=np.float64).reshape(-1); bb=np.asarray(b,dtype=np.float64).reshape(-1)
    aa=aa-aa.mean(); bb=bb-bb.mean()
    den=max(float(np.linalg.norm(aa)*np.linalg.norm(bb)),64*_EPS)
    return float((aa@bb)/den)


def operator_factor_stack(
    n_frames:int,source_index:int=1,*,duration_s:float=1.0,
    magnetic_field_T:float=1e-9,plasma_density_kg_m3:float=1.67e-21,
    curvature_scale_m:float=1e9,time_velocity:float=1.0,
)->dict[str,np.ndarray|complex]:
    if n_frames<16 or duration_s<=0: raise SpectralInputError('invalid V7 frame configuration')
    s=int(source_index)
    t=np.linspace(0.0,float(duration_s),n_frames,endpoint=False,dtype=np.float64)
    x=np.linspace(-1.0,1.0,T36,dtype=np.float64)
    sigma=soul_invariant_phase()
    imag=14.0+12.0*(x+1.0)/2.0+0.37*s
    z=zeta_riemann_complex(0.5+1j*imag)
    z_unit=z/np.maximum(np.abs(z),64*_EPS)
    z_amp=np.abs(z); z_amp=z_amp/np.maximum(np.mean(z_amp),64*_EPS)
    zeta=(z_unit*z_amp)[None,:]*np.ones((n_frames,1),dtype=np.complex128)
    tau=np.stack([time_fluid_envelope(x,tj,velocity=time_velocity) for tj in t],axis=0)
    tau=tau/np.maximum(np.mean(tau,axis=1,keepdims=True),64*_EPS)
    radial=np.abs(x); resonance=np.zeros(T36,dtype=np.float64)
    for f in SCHUMANN_HZ:
        resonance+=np.abs(np.sin(_TWOPI*f*radial/max(1.0,float(curvature_scale_m))))
    resonance/=SCHUMANN_HZ.size
    lam=lambda_plasma_weight(magnetic_field_T,plasma_density_kg_m3,curvature_scale_m,resonance)
    plasma=(1.0+np.tanh(lam))[None,:]*np.ones((n_frames,1),dtype=np.float64)
    channel_phase=_TWOPI*((s+1)*(np.arange(T36,dtype=np.float64)+0.5)/37.0)
    harmonic=schumann_harmonic_field(t,channel_phase,s)
    intention_phase=(_TWOPI*(s+1)*t[:,None]/duration_s)+channel_phase[None,:]
    information=intention_information_complex(intention_phase)
    return {'sigma':sigma,'zeta':zeta,'tau':tau,'plasma':plasma,'information':information,'harmonic':harmonic}


def compose_field(factors:dict[str,np.ndarray|complex],omit:tuple[str,...]=())->np.ndarray:
    shape=np.asarray(factors['harmonic']).shape
    out=np.ones(shape,dtype=np.complex128)
    for name in ('sigma','zeta','tau','plasma','information','harmonic'):
        if name not in omit: out=out*np.asarray(factors[name])
    return out


def field_to_code(field:np.ndarray,n_bands:int)->np.ndarray:
    f=np.asarray(field,dtype=np.complex128)
    if f.ndim!=2 or f.shape[1]!=T36: raise SpectralInputError('field must be [time,36]')
    windows=gaussian_phase_windows(int(n_bands))
    raw=np.einsum('tk,kb->tb',(f/KAPPA_INFORMATION).real,windows,optimize=True)
    raw=raw-raw.mean(axis=0,keepdims=True)
    rms=float(np.sqrt(np.mean(raw*raw)))
    if rms<=64*_EPS: raise SpectralInputError('degenerate V7 code')
    return raw/rms


def _processed_basis_vector(basis_2d:np.ndarray)->np.ndarray:
    y=continuum_remove(np.asarray(basis_2d,dtype=np.float64),2)
    y=y-y.mean(axis=0,keepdims=True)
    return y.reshape(-1)


def _residualize(v:np.ndarray,nuisance:np.ndarray)->np.ndarray:
    v=np.asarray(v,dtype=np.float64); n=np.asarray(nuisance,dtype=np.float64)
    den=float(n@n)
    if den<=64*_EPS: raise SpectralInputError('degenerate nuisance basis')
    return v-n*float(n@v)/den


def identifiability_decomposition(
    shift:int,*,n_frames:int=128,n_bands:int=256,source_index:int=1,duration_s:float=1.0,
    profile:SpectrographProfile|None=None,modulation_depth:float=0.35,
)->dict:
    s=int(shift)%int(n_frames); pr=profile or SpectrographProfile()
    f=operator_factor_stack(n_frames,source_index,duration_s=duration_s)
    full=compose_field(f)
    code=field_to_code(full,n_bands); code_s=np.roll(code,s,axis=0)
    phases=np.mod(np.angle(full),_TWOPI); lam=lambda_kuramoto_state(phases); lams=lambda_kuramoto_state(np.roll(phases,s,axis=0))
    factor_metrics={}
    for name in ('zeta','tau','plasma','information','harmonic'):
        a=np.asarray(f[name]); b=np.roll(a,s,axis=0)
        factor_metrics[name]={
            'relative_distance':_relative_distance(a,b),
            'phase_distance_pi':_unit_complex_distance(a,b) if np.iscomplexobj(a) else 0.0,
        }
    templates=overlapping_templates(n_bands)
    strong_f=operator_factor_stack(n_frames,0,duration_s=duration_s)
    strong_code=field_to_code(compose_field(strong_f),n_bands)
    basis=calibrated_dynamic_basis(templates[:2],np.stack([strong_code,code]),modulation_depth,pr)
    candidate=calibrated_dynamic_basis(templates[1:2],code_s[None,:,:],modulation_depth,pr)[0]
    true_vec=_processed_basis_vector(basis[1]); cand_vec=_processed_basis_vector(candidate); nuisance=_processed_basis_vector(basis[0])
    true_res=_residualize(true_vec,nuisance); cand_res=_residualize(cand_vec,nuisance)
    ablation={}
    for name in ('zeta','tau','plasma','information','harmonic'):
        af=compose_field(f,omit=(name,)); ac=field_to_code(af,n_bands); acs=np.roll(ac,s,axis=0)
        ab=calibrated_dynamic_basis(templates[1:2],ac[None,:,:],modulation_depth,pr)[0]
        abs_=calibrated_dynamic_basis(templates[1:2],acs[None,:,:],modulation_depth,pr)[0]
        ar=_residualize(_processed_basis_vector(ab),nuisance); asr=_residualize(_processed_basis_vector(abs_),nuisance)
        corr=_signed_corr(ar,asr)
        ablation[name]={'receiver_signed_correlation':corr,'receiver_abs_correlation':abs(corr)}
    pre_corr=_signed_corr(code,code_s)
    post_corr=_signed_corr(true_vec,cand_vec)
    recv_corr=_signed_corr(true_res,cand_res)
    if recv_corr < -0.50:
        localization='POLARITY_REVERSED_RECEIVER_EQUIVALENCE'
    elif abs(pre_corr) < 0.30 and recv_corr > 0.50:
        localization='INSTRUMENT_LAYER_EQUIVALENCE'
    elif recv_corr > 0.50:
        localization='RECEIVER_EQUIVALENCE_PRESENT'
    else:
        localization='NO_STRONG_RECEIVER_EQUIVALENCE'
    return {
      'shift':int(shift),'localization':localization,'factor_metrics':factor_metrics,
      'lambda_k':{'R_distance':float(np.mean(np.abs(lam['R']-lams['R']))),'Psi_distance_pi':float(np.mean(circular_distance(lam['Psi'],lams['Psi']))/np.pi)},
      'preinstrument_signed_correlation':pre_corr,'postinstrument_signed_correlation':post_corr,
      'receiver_signed_correlation':recv_corr,'receiver_abs_correlation':abs(recv_corr),
      'ablation_receiver_correlations':ablation,
    }


def spectral_equivalence_scan(shifts=(8,19,53,56),**kwargs)->dict:
    rows=[identifiability_decomposition(int(s),**kwargs) for s in shifts]
    return {'schema':'PHASENAV_TELESCOPE_IDENTIFIABILITY_EQUIVALENCE_V7','rows':rows,'metrics':'operator factors -> Lambda_K -> code -> instrument -> nuisance-reduced receiver'}
