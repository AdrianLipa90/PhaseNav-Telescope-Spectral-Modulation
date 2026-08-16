"""Covariance helpers for GLS reconstruction."""
import numpy as np

def diagonal_covariance(variance):
    v=np.asarray(variance,dtype=float).reshape(-1)
    if np.any(~np.isfinite(v)) or np.any(v<=0): raise ValueError("variance must be finite and positive")
    return np.diag(v)

def regularize_covariance(covariance, relative_floor=1e-10):
    c=np.asarray(covariance,dtype=float)
    if c.ndim!=2 or c.shape[0]!=c.shape[1]: raise ValueError("covariance must be square")
    c=0.5*(c+c.T)
    scale=max(float(np.trace(c))/max(c.shape[0],1),np.finfo(float).tiny)
    return c + np.eye(c.shape[0])*(relative_floor*scale)
__all__=["diagonal_covariance","regularize_covariance"]
