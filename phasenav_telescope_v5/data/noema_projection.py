"""Projection hook for NOEMA/T36-compatible arrays."""
import numpy as np

def project_to_t36(values, axis=-1):
    a=np.asarray(values)
    if a.shape[axis]!=36: raise ValueError("NOEMA/PhaseNav projection requires an axis of length 36")
    return np.moveaxis(a,axis,-1)
__all__=["project_to_t36"]
