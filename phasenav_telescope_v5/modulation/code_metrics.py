"""Code separability and correlation metrics."""
from phasenav_telescope.modulation import code_cross_correlation

def gram_condition(codes):
    import numpy as np
    c=np.asarray(codes,dtype=float)
    if c.ndim!=3: raise ValueError("codes must have shape (sources,frames,bands)")
    gram=np.einsum("stb,rtb->sr",c,c,optimize=True)/(c.shape[1]*c.shape[2])
    return float(np.linalg.cond(gram)), gram

__all__=["code_cross_correlation","gram_condition"]
