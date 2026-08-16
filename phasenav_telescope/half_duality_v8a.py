from __future__ import annotations
import numpy as np
from .core import T36, SpectralInputError

_EPS=np.finfo(np.float64).tiny

def interleaved_pairs()->tuple[tuple[int,int],...]:
    return tuple((2*i,2*i+1) for i in range(T36//2))

def shifted_nearest_pairs()->tuple[tuple[int,int],...]:
    return tuple((2*i+1,(2*i+2)%T36) for i in range(T36//2))

def half_offset_pairs()->tuple[tuple[int,int],...]:
    return tuple((i,i+T36//2) for i in range(T36//2))

def reversed_pairs()->tuple[tuple[int,int],...]:
    return tuple((i,T36-1-i) for i in range(T36//2))

def validate_pairing(pairs):
    flat=[int(x) for p in pairs for x in p]
    if len(pairs)!=T36//2 or sorted(flat)!=list(range(T36)):
        raise SpectralInputError('pairing must be a perfect matching of T36')
    return tuple((int(a),int(b)) for a,b in pairs)

def radial_pair_defect(field:np.ndarray,pairs=None)->float:
    f=np.asarray(field,dtype=np.complex128)
    if f.ndim!=2 or f.shape[1]!=T36:
        raise SpectralInputError('field must have shape (frames,36)')
    p=validate_pairing(interleaved_pairs() if pairs is None else pairs)
    amp=np.maximum(np.abs(f),_EPS)
    vals=[]
    for a,b in p:
        lr=np.log(amp[:,a]/amp[:,b])
        vals.append(np.mean(lr*lr))
    return float(np.mean(vals))

def random_perfect_matching(rng:np.random.Generator):
    idx=rng.permutation(T36)
    return tuple((int(idx[2*i]),int(idx[2*i+1])) for i in range(T36//2))

def random_null(field:np.ndarray,*,n:int=1000,seed:int=20260816)->dict:
    if n<32:
        raise SpectralInputError('random null requires at least 32 matchings')
    rng=np.random.default_rng(int(seed))
    vals=np.array([radial_pair_defect(field,random_perfect_matching(rng)) for _ in range(int(n))],dtype=np.float64)
    mu=float(vals.mean()); sd=float(vals.std(ddof=0)); frozen=radial_pair_defect(field,interleaved_pairs())
    return {
        'n':int(n),'seed':int(seed),'mean':mu,'std':sd,
        'frozen_interleaved':frozen,
        'z_score':float((frozen-mu)/sd) if sd>0 else float('nan'),
        'p_le_frozen':float(np.mean(vals<=frozen)),
    }

def feasibility_packet(field:np.ndarray,*,n_random:int=1000,seed:int=20260816)->dict:
    return {
      'schema':'PHASENAV_TELESCOPE_HALF_DUALITY_FEASIBILITY_V8A',
      'status':'CANDIDATE_NOT_PROMOTED',
      'frozen_pairing':'INTERLEAVED_(0,1),(2,3),...,(34,35)',
      'defects':{
        'interleaved':radial_pair_defect(field,interleaved_pairs()),
        'shifted_nearest':radial_pair_defect(field,shifted_nearest_pairs()),
        'half_offset':radial_pair_defect(field,half_offset_pairs()),
        'reversed':radial_pair_defect(field,reversed_pairs()),
      },
      'random_null':random_null(field,n=n_random,seed=seed),
      'claim_boundary':'The probe is independent of V7 shift labels. It does not identify telescope T36 with the Secret-of-a-Half theta state.',
    }
