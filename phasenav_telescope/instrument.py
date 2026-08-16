from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from .core import SpectralInputError, continuum_remove

_EPS=np.finfo(np.float64).eps

@dataclass(frozen=True)
class SpectrographProfile:
    lsf_sigma_px: float=1.15
    temporal_memory: float=0.16
    wavelength_jitter_sigma_px: float=0.18
    gain_drift_fraction: float=0.025
    bad_pixel_fraction: float=0.004
    read_noise_sigma: float=0.035
    shot_noise_scale: float=0.055
    correlated_noise: float=0.25

    def validate(self):
        if not (0.0 <= self.temporal_memory < 0.95): raise SpectralInputError('temporal_memory must be in [0,0.95)')
        if self.lsf_sigma_px < 0 or self.wavelength_jitter_sigma_px < 0: raise SpectralInputError('negative width/jitter')
        if not (0 <= self.bad_pixel_fraction < 0.2): raise SpectralInputError('bad_pixel_fraction out of range')
        return self
    def to_dict(self): return asdict(self)

def _gaussian_kernel(sigma:float)->np.ndarray:
    if sigma<=1e-12: return np.array([1.0])
    r=max(1,int(np.ceil(4*sigma))); x=np.arange(-r,r+1,dtype=np.float64)
    k=np.exp(-0.5*(x/sigma)**2); return k/k.sum()

def spectral_lsf(x:np.ndarray,sigma_px:float)->np.ndarray:
    a=np.asarray(x,dtype=np.float64)
    if a.ndim not in (1,2,3) or not np.all(np.isfinite(a)): raise SpectralInputError('invalid LSF input')
    k=_gaussian_kernel(float(sigma_px)); r=k.size//2
    flat=a.reshape(-1,a.shape[-1]); pad=np.pad(flat,((0,0),(r,r)),mode='edge')
    out=np.empty_like(flat)
    for j in range(flat.shape[1]): out[:,j]=pad[:,j:j+k.size]@k
    return out.reshape(a.shape)

def temporal_response(x:np.ndarray,memory:float)->np.ndarray:
    a=np.asarray(x,dtype=np.float64)
    if a.ndim<2 or not np.all(np.isfinite(a)): raise SpectralInputError('invalid temporal response input')
    m=float(memory)
    if not (0<=m<0.95): raise SpectralInputError('invalid temporal memory')
    y=np.empty_like(a); y[...,0,:]=a[...,0,:]
    for t in range(1,a.shape[-2]): y[...,t,:]=(1-m)*a[...,t,:]+m*y[...,t-1,:]
    return y

def shift_rows_fractional(x:np.ndarray, shifts:np.ndarray)->np.ndarray:
    a=np.asarray(x,dtype=np.float64); s=np.asarray(shifts,dtype=np.float64)
    if a.ndim!=2 or s.shape!=(a.shape[0],): raise SpectralInputError('row shift shape mismatch')
    grid=np.arange(a.shape[1],dtype=np.float64); out=np.empty_like(a)
    for i,di in enumerate(s): out[i]=np.interp(grid-di,grid,a[i],left=a[i,0],right=a[i,-1])
    return out

def calibrated_templates(templates:np.ndarray,profile:SpectrographProfile)->np.ndarray:
    profile.validate(); return spectral_lsf(np.asarray(templates,dtype=np.float64),profile.lsf_sigma_px)

def calibrated_dynamic_basis(templates:np.ndarray,codes:np.ndarray,modulation_depth:float,profile:SpectrographProfile)->np.ndarray:
    profile.validate(); t=np.asarray(templates,dtype=np.float64); c=np.asarray(codes,dtype=np.float64)
    if t.ndim!=2 or c.ndim!=3 or c.shape[0]!=t.shape[0] or c.shape[2]!=t.shape[1]: raise SpectralInputError('template/code mismatch')
    b=float(modulation_depth)*t[:,None,:]*c
    b=temporal_response(b,profile.temporal_memory)
    return spectral_lsf(b,profile.lsf_sigma_px)

def simulate_instrument(preinstrument:np.ndarray,*,seed:int,profile:SpectrographProfile)->tuple[np.ndarray,dict]:
    profile.validate(); rng=np.random.default_rng(seed); y=np.asarray(preinstrument,dtype=np.float64)
    if y.ndim!=2 or not np.all(np.isfinite(y)): raise SpectralInputError('invalid instrument input')
    y=temporal_response(y[None,...],profile.temporal_memory)[0]
    y=spectral_lsf(y,profile.lsf_sigma_px)
    jitter=rng.normal(0.0,profile.wavelength_jitter_sigma_px,size=y.shape[0]); y=shift_rows_fractional(y,jitter)
    tt=np.linspace(0,1,y.shape[0],endpoint=False); gain=1.0+profile.gain_drift_fraction*(0.65*np.sin(2*np.pi*1.7*tt+0.3)+0.35*np.sin(2*np.pi*0.37*tt))
    y=y*gain[:,None]
    sigma=profile.read_noise_sigma+profile.shot_noise_scale*np.sqrt(np.maximum(np.abs(y),0.0)+0.05)
    white=rng.normal(size=y.shape)*sigma
    corr=0.5*np.roll(white,1,axis=1)+0.3*white+0.2*np.roll(white,-1,axis=1)
    y=y+(1-profile.correlated_noise)*white+profile.correlated_noise*corr
    n_bad=max(0,int(round(profile.bad_pixel_fraction*y.shape[1])))
    bad=np.zeros(y.shape[1],dtype=bool)
    if n_bad:
        idx=rng.choice(y.shape[1],size=n_bad,replace=False); bad[idx]=True
        y[:,idx]+=rng.normal(0,6*profile.read_noise_sigma,size=(y.shape[0],n_bad))
    return y,{'jitter_px':jitter,'gain':gain,'bad_pixel_mask':bad}

def estimate_dynamic_amplitudes(observation:np.ndarray,basis:np.ndarray,good_mask:np.ndarray|None=None,detrend_degree:int=2)->np.ndarray:
    y=np.asarray(observation,dtype=np.float64); b=np.asarray(basis,dtype=np.float64)
    if y.ndim!=2 or b.ndim!=3 or b.shape[1:]!=y.shape: raise SpectralInputError('dynamic basis shape mismatch')
    yd=continuum_remove(y,detrend_degree)
    bf=continuum_remove(b.reshape(-1,b.shape[-1]),detrend_degree).reshape(b.shape)
    yc=yd-yd.mean(axis=0,keepdims=True)
    bc=bf-bf.mean(axis=1,keepdims=True)
    if good_mask is not None:
        m=np.asarray(good_mask,dtype=bool)
        if m.shape!=(y.shape[1],): raise SpectralInputError('good mask shape mismatch')
        yc=yc[:,m]; bc=bc[:,:,m]
    B=bc.reshape(bc.shape[0],-1).T; v=yc.reshape(-1)
    g=B.T@B
    if np.linalg.cond(g)>1e10: raise SpectralInputError('instrument basis ill-conditioned')
    return np.linalg.solve(g,B.T@v)
