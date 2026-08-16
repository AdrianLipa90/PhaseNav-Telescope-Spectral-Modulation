from __future__ import annotations
import numpy as np
from .core import T36, SpectralInputError
from .modulation import gaussian_phase_windows
from .invariants import (
    KAPPA_INFORMATION, soul_invariant_phase, zeta_riemann_complex,
    time_fluid_envelope, lambda_plasma_weight,
    intention_information_complex, schumann_harmonic_field,
)

_EPS=np.finfo(np.float64).eps


def unified_operator_field(
    n_sources:int,n_frames:int,*,duration_s:float=1.0,
    magnetic_field_T:float=1e-9,plasma_density_kg_m3:float=1.67e-21,
    curvature_scale_m:float=1e9,time_velocity:float=1.0,
)->np.ndarray:
    if n_sources<1 or n_frames<16 or duration_s<=0:
        raise SpectralInputError('need >=1 source, >=16 frames and positive duration')
    if n_sources>8:
        raise SpectralInputError('V3 validation supports at most 8 simultaneous sources')
    t=np.linspace(0.0,float(duration_s),n_frames,endpoint=False,dtype=np.float64)
    x=np.linspace(-1.0,1.0,T36,dtype=np.float64)
    sigma=soul_invariant_phase()
    out=np.empty((n_sources,n_frames,T36),dtype=np.complex128)
    for s in range(n_sources):
        imag=14.0+12.0*(x+1.0)/2.0+0.37*s
        z=zeta_riemann_complex(0.5+1j*imag)
        z_unit=z/np.maximum(np.abs(z),64*_EPS)
        z_amp=np.abs(z); z_amp=z_amp/np.maximum(np.mean(z_amp),64*_EPS)
        tau=np.empty((n_frames,T36),dtype=np.float64)
        for j,tj in enumerate(t):
            tau[j]=time_fluid_envelope(x,tj,velocity=time_velocity)
        tau=tau/np.maximum(np.mean(tau,axis=1,keepdims=True),64*_EPS)
        radial=np.abs(x)
        resonance=np.zeros(T36,dtype=np.float64)
        from .invariants import SCHUMANN_HZ
        for f in SCHUMANN_HZ:
            resonance+=np.abs(np.sin(2.0*np.pi*f*radial/max(1.0,float(curvature_scale_m))))
        resonance/=SCHUMANN_HZ.size
        lam=lambda_plasma_weight(magnetic_field_T,plasma_density_kg_m3,curvature_scale_m,resonance)
        lam_bounded=np.tanh(lam)
        channel_phase=2.0*np.pi*((s+1)*(np.arange(T36,dtype=np.float64)+0.5)/37.0)
        harmonic=schumann_harmonic_field(t,channel_phase,s)
        intention_phase=(2.0*np.pi*(s+1)*t[:,None]/duration_s)+channel_phase[None,:]
        info=intention_information_complex(intention_phase)
        out[s]=sigma*z_unit[None,:]*z_amp[None,:]*tau*(1.0+lam_bounded[None,:])*info*harmonic
    if not np.all(np.isfinite(out.real)) or not np.all(np.isfinite(out.imag)):
        raise SpectralInputError('unified operator field is non-finite')
    return out


def unified_phase36_trajectories(*args,**kwargs)->np.ndarray:
    field=unified_operator_field(*args,**kwargs)
    return np.mod(np.angle(field),2.0*np.pi)


def unified_modulation_codes(n_sources:int,n_frames:int,n_bands:int,**kwargs)->tuple[np.ndarray,np.ndarray,np.ndarray]:
    field=unified_operator_field(n_sources,n_frames,**kwargs)
    phases=np.mod(np.angle(field),2.0*np.pi)
    windows=gaussian_phase_windows(n_bands)
    normalized_field=field/KAPPA_INFORMATION
    raw=np.einsum('stk,kb->stb',normalized_field.real,windows,optimize=True)
    raw=raw-raw.mean(axis=1,keepdims=True)
    rms=np.sqrt(np.mean(raw*raw,axis=1,keepdims=True))
    if np.any(rms<=64*_EPS):
        raise SpectralInputError('degenerate unified modulation code')
    codes=raw/rms
    return codes,phases,field
