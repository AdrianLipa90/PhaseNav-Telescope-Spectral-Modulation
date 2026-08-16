from __future__ import annotations
import math
import numpy as np
from .core import T36, SpectralInputError

KAPPA_INFORMATION = math.log(2.0)/(24.0*math.pi)
SCHUMANN_HZ = np.array([7.83,14.3,20.8,27.3,33.8],dtype=np.float64)
RIEMANN_ZEROS_V3 = np.array([0.5+14.1347j,0.5+21.0220j,0.5+25.0109j],dtype=np.complex128)
MU0 = 4.0*math.pi*1e-7
C_LIGHT = 299_792_458.0


def soul_invariant_phase(n:int=128,gauge:float=0.5)->complex:
    """Source-faithful closed-loop holonomy prototype from the 2025 telescope paper.

    It is retained as a computational invariant, not asserted as a physical observable.
    """
    if n < 8 or not np.isfinite(gauge):
        raise SpectralInputError('invalid soul invariant parameters')
    theta=np.linspace(0.0,2.0*np.pi,n,endpoint=False)
    loop=np.column_stack([np.cos(theta),np.sin(theta),np.zeros(n)])
    deltas=np.diff(loop,axis=0)
    lengths=np.linalg.norm(deltas,axis=1)
    integrand=float(np.sum(np.full(n-1,float(gauge))*lengths))
    return complex(np.exp(1j*integrand))


def zeta_riemann_complex(s_values:np.ndarray,zeros:np.ndarray=RIEMANN_ZEROS_V3)->np.ndarray:
    """Finite-product zeta modulation used by the source prototype, preserving complex phase."""
    s=np.asarray(s_values,dtype=np.complex128)
    if not np.all(np.isfinite(s.real)) or not np.all(np.isfinite(s.imag)):
        raise SpectralInputError('non-finite zeta coordinate')
    prod=np.ones_like(s,dtype=np.complex128)
    for z in np.asarray(zeros,dtype=np.complex128).reshape(-1):
        prod*=s-(z+1e-12)
    return prod


def time_fluid_envelope(coords:np.ndarray,t:float,velocity:float=1.0)->np.ndarray:
    """Bounded 1D specialization of the source TimeFluidInvariant exponential envelope."""
    x=np.asarray(coords,dtype=np.float64)
    if x.ndim!=1 or x.size<8 or not np.all(np.isfinite(x)) or not np.isfinite(t) or not np.isfinite(velocity):
        raise SpectralInputError('invalid time-fluid input')
    gx=np.gradient(x)
    lap=np.gradient(gx)
    expo=-0.5*(float(velocity)**2)*lap*float(t)
    return np.exp(np.clip(expo,-40.0,40.0))


def lambda_plasma_weight(B_T:float,rho:float,L_m:float,resonance:np.ndarray)->np.ndarray:
    """Source LambdaPlasmaOperator, evaluated vectorially in SI units."""
    rho_safe=max(float(rho),1e-30); L_safe=max(float(L_m),1e-30)
    r=np.asarray(resonance,dtype=np.float64)
    if not np.all(np.isfinite(r)) or not np.isfinite(B_T):
        raise SpectralInputError('invalid plasma input')
    return ((float(B_T)**2)/(MU0*rho_safe*(C_LIGHT**2)))*(1.0/(L_safe**2))*r


def intention_information_complex(phase:np.ndarray|float)->np.ndarray:
    """Canonical intention/information operator: kappa * exp(i*phase), kappa=ln2/(24pi)."""
    ph=np.asarray(phase,dtype=np.float64)
    if not np.all(np.isfinite(ph)):
        raise SpectralInputError('invalid intention/information phase')
    return KAPPA_INFORMATION*np.exp(1j*ph)


def schumann_harmonic_field(t_s:np.ndarray,channel_phase:np.ndarray,source_index:int)->np.ndarray:
    """V3 extension: use the source Schumann harmonic set as temporal phase carriers.

    Different sources use deterministic harmonic permutations, but no orthogonality is imposed.
    """
    t=np.asarray(t_s,dtype=np.float64).reshape(-1,1)
    cp=np.asarray(channel_phase,dtype=np.float64).reshape(1,-1)
    if cp.shape[1]!=T36 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(cp)):
        raise SpectralInputError('invalid harmonic field input')
    idx=(np.arange(T36,dtype=np.int64)+int(source_index))%SCHUMANN_HZ.size
    f=SCHUMANN_HZ[idx][None,:]
    harmonic_order=1.0+((np.arange(T36)+2*int(source_index))%4)[None,:]
    return np.exp(1j*(2.0*np.pi*f*t*harmonic_order+cp))
