from __future__ import annotations
import numpy as np
from .core import SpectralInputError, continuum_remove

def estimate_dynamic_amplitudes_gls(observation,basis,variance,good_mask=None,detrend_degree=2):
    y=np.asarray(observation,dtype=np.float64); b=np.asarray(basis,dtype=np.float64); var=np.asarray(variance,dtype=np.float64)
    if y.ndim!=2 or b.ndim!=3 or b.shape[1:]!=y.shape: raise SpectralInputError('dynamic basis shape mismatch')
    if var.shape not in (y.shape,(y.shape[1],)): raise SpectralInputError('variance shape mismatch')
    if np.any(var<=0) or not np.all(np.isfinite(var)): raise SpectralInputError('invalid variance')
    yd=continuum_remove(y,detrend_degree); bf=continuum_remove(b.reshape(-1,b.shape[-1]),detrend_degree).reshape(b.shape)
    yc=yd-yd.mean(axis=0,keepdims=True); bc=bf-bf.mean(axis=1,keepdims=True)
    vv=np.broadcast_to(var,y.shape)
    if good_mask is not None:
        m=np.asarray(good_mask,dtype=bool); yc=yc[:,m]; bc=bc[:,:,m]; vv=vv[:,m]
    B=bc.reshape(bc.shape[0],-1).T; v=yc.reshape(-1); w=1.0/np.maximum(vv.reshape(-1),np.finfo(np.float64).tiny)
    BW=B*w[:,None]; g=B.T@BW; rhs=B.T@(w*v)
    if np.linalg.cond(g)>1e10: raise SpectralInputError('GLS basis ill-conditioned')
    return np.linalg.solve(g,rhs)
