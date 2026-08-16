"""Nuisance-subspace projection utilities."""
import numpy as np

def residualize(vector, nuisance):
    v=np.asarray(vector,dtype=float).reshape(-1)
    n=np.asarray(nuisance,dtype=float)
    if n.ndim==1: n=n[:,None]
    if n.shape[0]!=v.size: raise ValueError("nuisance basis length mismatch")
    beta=np.linalg.lstsq(n,v,rcond=None)[0]
    return v-n@beta
__all__=["residualize"]
