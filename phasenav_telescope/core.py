from __future__ import annotations
import numpy as np

T36 = 36
_EPS = np.finfo(np.float64).eps

class SpectralInputError(ValueError):
    """Raised when spectral inputs violate the fail-closed contract."""

def _as_batch(x: np.ndarray) -> tuple[np.ndarray, bool]:
    a=np.asarray(x,dtype=np.float64); squeeze=a.ndim==1
    if squeeze: a=a[None,:]
    if a.ndim!=2: raise SpectralInputError("spectra must have shape (bands,) or (batch,bands)")
    if a.shape[1]<8: raise SpectralInputError("at least 8 spectral samples are required")
    if not np.all(np.isfinite(a)): raise SpectralInputError("spectra contain NaN/Inf")
    return a,squeeze

def continuum_remove(spectra: np.ndarray, degree: int=2) -> np.ndarray:
    x,squeeze=_as_batch(spectra)
    if degree<0 or degree>5: raise SpectralInputError("continuum degree must be in [0,5]")
    u=np.linspace(-1.0,1.0,x.shape[1],dtype=np.float64)
    design=np.vander(u,N=degree+1,increasing=True)
    pinv=np.linalg.pinv(design)
    y=x-(x@pinv.T)@design.T
    return y[0] if squeeze else y

def detrend_templates(templates: np.ndarray, degree: int=2) -> np.ndarray:
    t=np.asarray(templates,dtype=np.float64)
    if t.ndim!=2 or t.shape[1]<8 or not np.all(np.isfinite(t)):
        raise SpectralInputError("templates must have shape (sources,bands) and be finite")
    return continuum_remove(t,degree)
