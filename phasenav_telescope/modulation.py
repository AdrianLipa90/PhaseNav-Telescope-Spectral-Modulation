from __future__ import annotations
import numpy as np
from .core import T36, SpectralInputError, continuum_remove, detrend_templates

_EPS=np.finfo(np.float64).eps

def gaussian_phase_windows(n_bands:int,n_channels:int=T36)->np.ndarray:
    if n_channels!=T36: raise SpectralInputError("canonical PhaseNav code space is exactly T36")
    if n_bands<4*T36: raise SpectralInputError("T36 modulation requires >=144 spectral samples; no padding")
    axis=np.arange(n_bands,dtype=np.float64)
    centers=np.linspace(0.0,n_bands-1,n_channels,dtype=np.float64)
    sigma=max(2.0,n_bands/18.0)
    w=np.exp(-0.5*((axis[None,:]-centers[:,None])/sigma)**2)
    denom=w.sum(axis=0,keepdims=True)
    if np.any(denom<=_EPS): raise SpectralInputError("degenerate spectral window bank")
    return w/denom

def phase36_trajectories(n_sources:int,n_frames:int)->np.ndarray:
    """Deterministic T36 trajectories with distinct integer temporal windings.

    phi[s,t,k] = base[s,k] + 2*pi*(s+1)*t/T.
    Distinct integer carriers are orthogonal over a complete frame cycle, while
    the 36 channel offsets preserve a finite PhaseNav trajectory at each frame.
    """
    if n_sources<1 or n_frames<8: raise SpectralInputError("need >=1 source and >=8 frames")
    if n_sources>=n_frames//2: raise SpectralInputError("too many sources for distinct real carrier frequencies")
    k=np.arange(T36,dtype=np.float64)
    t=np.arange(n_frames,dtype=np.float64)
    out=np.empty((n_sources,n_frames,T36),dtype=np.float64)
    for s in range(n_sources):
        base=2.0*np.pi*((s+1)*(k+0.5)/37.0)
        out[s]=np.mod(base[None,:]+2.0*np.pi*(s+1)*t[:,None]/n_frames,2.0*np.pi)
    return out

def phase36_modulation_codes(phases:np.ndarray,n_bands:int)->np.ndarray:
    p=np.asarray(phases,dtype=np.float64)
    if p.ndim!=3 or p.shape[2]!=T36 or not np.all(np.isfinite(p)):
        raise SpectralInputError("phases must have shape (sources,frames,36) and be finite")
    w=gaussian_phase_windows(n_bands)
    raw=np.einsum("stk,kb->stb",np.cos(p),w,optimize=True)
    raw=raw-raw.mean(axis=1,keepdims=True)
    rms=np.sqrt(np.mean(raw*raw,axis=1,keepdims=True))
    if np.any(rms<=64*_EPS): raise SpectralInputError("degenerate modulation code")
    code=raw/rms
    if not np.all(np.isfinite(code)): raise SpectralInputError("non-finite modulation code")
    return code

def code_cross_correlation(codes:np.ndarray)->np.ndarray:
    c=np.asarray(codes,dtype=np.float64)
    if c.ndim!=3 or not np.all(np.isfinite(c)): raise SpectralInputError("codes must have shape (sources,frames,bands)")
    return np.einsum("stb,rtb->sr",c,c,optimize=True)/(c.shape[1]*c.shape[2])

def mix_coded_sources(source_spectra:np.ndarray,amplitudes:np.ndarray,codes:np.ndarray,*,modulation_depth:float=0.35)->np.ndarray:
    s=np.asarray(source_spectra,dtype=np.float64); a=np.asarray(amplitudes,dtype=np.float64); c=np.asarray(codes,dtype=np.float64)
    if s.ndim!=2 or c.ndim!=3 or a.ndim!=1: raise SpectralInputError("invalid source/amplitude/code shapes")
    if s.shape[0]!=a.size or c.shape[0]!=a.size or s.shape[1]!=c.shape[2]: raise SpectralInputError("source/amplitude/code dimensions disagree")
    if not (0.0<modulation_depth<1.0): raise SpectralInputError("modulation_depth must be in (0,1)")
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(c)): raise SpectralInputError("non-finite mixer input")
    static=np.einsum("s,sb->b",a,s,optimize=True)
    mod=modulation_depth*np.einsum("s,sb,stb->tb",a,s,c,optimize=True)
    return static[None,:]+mod

def demodulate_coded_sources(observation:np.ndarray,codes:np.ndarray,*,modulation_depth:float=0.35,detrend_degree:int|None=2)->np.ndarray:
    y=np.asarray(observation,dtype=np.float64); c=np.asarray(codes,dtype=np.float64)
    if y.ndim!=2 or c.ndim!=3 or y.shape[0]!=c.shape[1] or y.shape[1]!=c.shape[2]: raise SpectralInputError("observation/codes shape mismatch")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(c)): raise SpectralInputError("observation/codes contain NaN/Inf")
    if not (0.0<modulation_depth<1.0): raise SpectralInputError("modulation_depth must be in (0,1)")
    yd=y if detrend_degree is None else continuum_remove(y,detrend_degree)
    yc=yd-yd.mean(axis=0,keepdims=True)
    gram=np.einsum("stb,rtb->bsr",c,c,optimize=True)
    rhs=np.einsum("stb,tb->bs",c,yc,optimize=True)
    cond=np.linalg.cond(gram)
    if np.any(~np.isfinite(cond)) or np.max(cond)>1e8: raise SpectralInputError("modulation code Gram matrix is ill-conditioned")
    coef=np.linalg.solve(gram,rhs[...,None])[...,0].T
    return coef/modulation_depth

def demodulate_coded_sources_scalar(observation:np.ndarray,codes:np.ndarray,*,modulation_depth:float=0.35,detrend_degree:int|None=2)->np.ndarray:
    y=np.asarray(observation,dtype=np.float64); c=np.asarray(codes,dtype=np.float64)
    if y.ndim!=2 or c.ndim!=3 or y.shape[0]!=c.shape[1] or y.shape[1]!=c.shape[2]: raise SpectralInputError("observation/codes shape mismatch")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(c)): raise SpectralInputError("observation/codes contain NaN/Inf")
    yd=y if detrend_degree is None else continuum_remove(y,detrend_degree)
    yc=yd-yd.mean(axis=0,keepdims=True)
    out=np.empty((c.shape[0],y.shape[1]),dtype=np.float64)
    for b in range(y.shape[1]):
        cb=c[:,:,b].T
        g=cb.T@cb
        if np.linalg.cond(g)>1e8: raise SpectralInputError("modulation code Gram matrix is ill-conditioned")
        out[:,b]=np.linalg.solve(g,cb.T@yc[:,b])/modulation_depth
    return out

def estimate_template_amplitudes(recovered:np.ndarray,templates:np.ndarray,*,detrend_degree:int|None=2)->np.ndarray:
    r=np.asarray(recovered,dtype=np.float64); tt=np.asarray(templates,dtype=np.float64); t=tt if detrend_degree is None else detrend_templates(tt,detrend_degree)
    if r.shape!=t.shape: raise SpectralInputError("recovered spectra and templates must have identical shape")
    denom=np.einsum("sb,sb->s",t,t)
    if np.any(denom<=64*_EPS): raise SpectralInputError("degenerate template")
    return np.einsum("sb,sb->s",r,t)/denom

def static_spectral_unmix(observation:np.ndarray,templates:np.ndarray,*,detrend_degree:int=2)->np.ndarray:
    y=np.asarray(observation,dtype=np.float64); t=detrend_templates(templates,detrend_degree)
    if y.ndim!=2 or y.shape[1]!=t.shape[1] or not np.all(np.isfinite(y)): raise SpectralInputError("invalid baseline input")
    mean=continuum_remove(y,detrend_degree).mean(axis=0)
    gram=t@t.T
    if not np.all(np.isfinite(gram)) or np.linalg.cond(gram)>1e10: raise SpectralInputError("template baseline is singular/ill-conditioned")
    return np.linalg.solve(gram,t@mean)
