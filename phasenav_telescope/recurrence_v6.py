from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np

from .core import T36, SpectralInputError
from .unified_modulation import unified_modulation_codes
from .instrument import SpectrographProfile, calibrated_dynamic_basis
from .invariants import KAPPA_INFORMATION, zeta_riemann_complex, time_fluid_envelope

_TWOPI=2.0*np.pi
_EPS=np.finfo(np.float64).eps


def circular_distance(a:np.ndarray,b:np.ndarray)->np.ndarray:
    d=np.angle(np.exp(1j*(np.asarray(a)-np.asarray(b))))
    return np.abs(d)


def epsilon_microstate(phases:np.ndarray,duration_s:float=1.0)->dict[str,np.ndarray]:
    """Derive epsilon microstate diagnostics from one T^36 phase trajectory.

    """
    ph=np.asarray(phases,dtype=np.float64)
    if ph.ndim!=2 or ph.shape[1]!=T36 or ph.shape[0]<16 or not np.all(np.isfinite(ph)):
        raise SpectralInputError('phases must be finite [time,36]')
    if duration_s<=0: raise SpectralInputError('duration_s must be positive')
    un=np.unwrap(ph,axis=0)
    dt=float(duration_s)/ph.shape[0]
    vel=np.gradient(un,dt,axis=0)
    winding=(un-un[0:1])/_TWOPI
    omega=np.mean(vel,axis=0)
    return {'phase':ph,'unwrapped_phase':un,'phase_velocity':vel,'winding':winding,'omega':omega}


def lambda_kuramoto_state(phases:np.ndarray)->dict[str,np.ndarray]:
    """Collective Lambda_K field from 36 epsilon phases.

    Lambda_K(t)=R(t) exp(i Psi(t)), where R/Psi are the Kuramoto order parameter.
    """
    ph=np.asarray(phases,dtype=np.float64)
    if ph.ndim!=2 or ph.shape[1]!=T36 or not np.all(np.isfinite(ph)):
        raise SpectralInputError('phases must be finite [time,36]')
    z=np.mean(np.exp(1j*ph),axis=1)
    return {'R':np.abs(z),'Psi':np.mod(np.angle(z),_TWOPI),'Lambda_complex':z}


def kuramoto_rhs(phases:np.ndarray,omega:np.ndarray,K:float)->np.ndarray:
    """All-to-all Kuramoto RHS for the epsilon phase ensemble."""
    ph=np.asarray(phases,dtype=np.float64).reshape(-1)
    om=np.asarray(omega,dtype=np.float64).reshape(-1)
    if ph.size!=T36 or om.size!=T36 or not np.all(np.isfinite(ph)) or not np.all(np.isfinite(om)) or not np.isfinite(K):
        raise SpectralInputError('invalid Kuramoto state')
    z=np.mean(np.exp(1j*ph))
    R=np.abs(z); Psi=np.angle(z)
    return om + float(K)*R*np.sin(Psi-ph)


def operator_components(n_frames:int,source_index:int=1,duration_s:float=1.0)->dict[str,np.ndarray]:
    """Expose source-specific Zeta and tau components used by the V3-V5 generator."""
    t=np.linspace(0.0,float(duration_s),n_frames,endpoint=False,dtype=np.float64)
    x=np.linspace(-1.0,1.0,T36,dtype=np.float64)
    imag=14.0+12.0*(x+1.0)/2.0+0.37*int(source_index)
    z=zeta_riemann_complex(0.5+1j*imag)
    zphase=np.mod(np.angle(z),_TWOPI)
    tau=np.stack([time_fluid_envelope(x,tj,velocity=1.0) for tj in t],axis=0)
    return {'zeta_phase':zphase,'tau':tau}


def _norm_frob(a:np.ndarray,b:np.ndarray)->float:
    aa=np.asarray(a,dtype=np.float64); bb=np.asarray(b,dtype=np.float64)
    den=max(float(np.linalg.norm(aa)),float(np.linalg.norm(bb)),64*_EPS)
    return float(np.linalg.norm(aa-bb)/den)


def shift_decomposition(phases:np.ndarray,codes:np.ndarray,templates:np.ndarray,shift:int,*,duration_s:float=1.0,profile:SpectrographProfile|None=None,modulation_depth:float=0.35)->dict:
    """Compare a trajectory with its circular time shift at micro, macro and instrument levels."""
    ph=np.asarray(phases,dtype=np.float64); c=np.asarray(codes,dtype=np.float64)
    if ph.ndim!=2 or ph.shape[1]!=T36: raise SpectralInputError('phase shape mismatch')
    if c.ndim!=2 or c.shape[0]!=ph.shape[0]: raise SpectralInputError('code shape mismatch')
    s=int(shift)%ph.shape[0]
    phs=np.roll(ph,s,axis=0); cs=np.roll(c,s,axis=0)
    micro=epsilon_microstate(ph,duration_s); micros=epsilon_microstate(phs,duration_s)
    lam=lambda_kuramoto_state(ph); lams=lambda_kuramoto_state(phs)
    macro_R=float(np.mean(np.abs(lam['R']-lams['R'])))
    macro_Psi=float(np.mean(circular_distance(lam['Psi'],lams['Psi']))/np.pi)
    micro_phase=float(np.mean(circular_distance(ph,phs))/np.pi)
    vel_scale=max(float(np.sqrt(np.mean(micro['phase_velocity']**2))),64*_EPS)
    micro_velocity=float(np.sqrt(np.mean((micro['phase_velocity']-micros['phase_velocity'])**2))/vel_scale)
    wind_scale=max(float(np.sqrt(np.mean(micro['winding']**2))),1.0)
    winding=float(np.sqrt(np.mean((micro['winding']-micros['winding'])**2))/wind_scale)
    code_distance=_norm_frob(c,cs)
    pr=profile or SpectrographProfile()
    t=np.asarray(templates,dtype=np.float64).reshape(1,-1)
    b0=calibrated_dynamic_basis(t,c[None,:,:],modulation_depth,pr)[0]
    b1=calibrated_dynamic_basis(t,cs[None,:,:],modulation_depth,pr)[0]
    instrument_distance=_norm_frob(b0,b1)
    return {
      'shift':int(shift),'macro_R_distance':macro_R,'macro_Psi_distance':macro_Psi,
      'micro_phase_distance':micro_phase,'micro_velocity_distance':micro_velocity,
      'winding_distance':winding,'preinstrument_code_distance':code_distance,
      'postinstrument_basis_distance':instrument_distance,
    }


def classify_recurrence(row:dict,*,macro_threshold:float=0.12,micro_threshold:float=0.20,instrument_threshold:float=0.12)->str:
    macro=max(float(row['macro_R_distance']),float(row['macro_Psi_distance']))
    micro=max(float(row['micro_phase_distance']),float(row['micro_velocity_distance']),float(row['winding_distance']))
    pre=float(row['preinstrument_code_distance']); post=float(row['postinstrument_basis_distance'])
    if macro<macro_threshold and micro>=micro_threshold:
        return 'COLLECTIVE_LAMBDA_RECURRENCE_WITH_DISTINCT_EPSILON_MICROSTATE'
    if macro<macro_threshold and micro<micro_threshold:
        return 'FULL_OR_NEAR_FULL_PHASE_RECURRENCE'
    if pre>=instrument_threshold and post<instrument_threshold:
        return 'INSTRUMENT_INDUCED_OBSERVATIONAL_DEGENERACY'
    return 'NO_LOW_DISTANCE_RECURRENCE_AT_THIS_SHIFT'


def scan_recurrence(*,n_frames:int=128,n_bands:int=256,source_index:int=1,max_shift:int=64,duration_s:float=1.0,profile:SpectrographProfile|None=None,modulation_depth:float=0.35)->dict:
    codes,phases,field=unified_modulation_codes(max(source_index+1,2),n_frames,n_bands,duration_s=duration_s)
    c=codes[source_index]; ph=phases[source_index]
    # Use a simple absorption-like template solely to propagate the code through the calibrated instrument basis.
    x=np.linspace(-1.0,1.0,n_bands); template=-np.exp(-0.5*(x/0.11)**2)
    rows=[]
    for shift in range(1,min(max_shift,n_frames-1)+1):
        row=shift_decomposition(ph,c,template,shift,duration_s=duration_s,profile=profile,modulation_depth=modulation_depth)
        row['classification']=classify_recurrence(row); rows.append(row)
    for key in ('macro_R_distance','macro_Psi_distance','micro_phase_distance','micro_velocity_distance','winding_distance','preinstrument_code_distance','postinstrument_basis_distance'):
        vals=np.asarray([r[key] for r in rows]); order=np.argsort(vals)[:8]
        minima=[{'shift':rows[int(i)]['shift'],'value':float(vals[int(i)])} for i in order]
        # attach only once later
        if key=='macro_R_distance': pass
    minima_by_metric={}
    for key in ('macro_R_distance','macro_Psi_distance','micro_phase_distance','micro_velocity_distance','winding_distance','preinstrument_code_distance','postinstrument_basis_distance'):
        vals=np.asarray([r[key] for r in rows]); order=np.argsort(vals)[:8]
        minima_by_metric[key]=[{'shift':rows[int(i)]['shift'],'value':float(vals[int(i)])} for i in order]
    aliases=[r for r in rows if r['classification']!='NO_LOW_DISTANCE_RECURRENCE_AT_THIS_SHIFT']
    return {
      'schema':'PHASENAV_TELESCOPE_RECURRENCE_DECOMPOSITION_V6',
      'diagnostic_mode':'recurrence_decomposition',
      'kappa_information':KAPPA_INFORMATION,'n_frames':n_frames,'n_bands':n_bands,'source_index':source_index,
      'lambda_definition':'Lambda_K(t)=R(t)*exp(i*Psi(t)) from the 36 epsilon phase ensemble',
      'epsilon_state':'phase, phase_velocity, omega, winding',
      'rows':rows,'classified_recurrences':aliases,'minima_by_metric':minima_by_metric,
      'boundary':'A low-distance recurrence is a property of this PhaseNav/CIEL computational model unless independently tied to instrumental or physical data.'
    }



def _processed_basis_vector(basis_2d:np.ndarray)->np.ndarray:
    from .core import continuum_remove
    x=np.asarray(basis_2d,dtype=np.float64)
    y=continuum_remove(x,2)
    y=y-y.mean(axis=0,keepdims=True)
    return y.reshape(-1)


def _residualize(v:np.ndarray,nuisance:np.ndarray)->np.ndarray:
    v=np.asarray(v,dtype=np.float64); n=np.asarray(nuisance,dtype=np.float64)
    den=float(n@n)
    if den<=64*_EPS: raise SpectralInputError('degenerate nuisance basis')
    return v-n*float(n@v)/den


def receiver_quotient_geometry(templates:np.ndarray,codes:np.ndarray,shift:int,*,profile:SpectrographProfile|None=None,modulation_depth:float=0.35)->dict:
    """Geometry actually seen by the V5 profile receiver after nuisance projection.

    Unconstrained least squares identifies +v and -v as the same one-dimensional
    subspace. signed_correlation exposes which aliases are polarity reversals rather
    than genuinely similar modulation trajectories.
    """
    t=np.asarray(templates,dtype=np.float64); c=np.asarray(codes,dtype=np.float64)
    if t.shape[0]<2 or c.shape[0]<2: raise SpectralInputError('need strong and weak channels')
    pr=profile or SpectrographProfile()
    b=calibrated_dynamic_basis(t[:2],c[:2],modulation_depth,pr)
    strong=_processed_basis_vector(b[0]); true=_residualize(_processed_basis_vector(b[1]),strong)
    cs=np.roll(c[1:2],int(shift),axis=1)
    cand=calibrated_dynamic_basis(t[1:2],cs,modulation_depth,pr)[0]
    cand=_residualize(_processed_basis_vector(cand),strong)
    den=max(float(np.linalg.norm(true)*np.linalg.norm(cand)),64*_EPS)
    corr=float((true@cand)/den)
    return {'shift':int(shift),'signed_residualized_correlation':corr,'subspace_correlation':abs(corr),'polarity_relation':'REVERSED' if corr<0 else 'SAME'}


def receiver_quotient_scan(*,n_frames:int=128,n_bands:int=256,max_shift:int=64,duration_s:float=1.0,profile:SpectrographProfile|None=None,modulation_depth:float=0.35)->dict:
    from .synthetic import overlapping_templates
    codes,_,_=unified_modulation_codes(2,n_frames,n_bands,duration_s=duration_s)
    templates=overlapping_templates(n_bands)
    rows=[receiver_quotient_geometry(templates,codes,s,profile=profile,modulation_depth=modulation_depth) for s in range(1,min(max_shift,n_frames-1)+1)]
    order=sorted(rows,key=lambda r:r['subspace_correlation'],reverse=True)
    return {'schema':'PHASENAV_TELESCOPE_RECEIVER_QUOTIENT_GEOMETRY_V6','receiver_equivalence':'unconstrained linear profile fit identifies v and -v as the same 1D subspace','rows':rows,'top_subspace_aliases':order[:12]}



def profile_improvement_stat(seed:int,weak_amplitude:float,shift:int|None=None,*,positive_candidate:bool=False,n_frames:int=128,n_bands:int=256,modulation_depth:float=0.35,duration_s:float=1.0,profile:SpectrographProfile|None=None)->dict:
    """V5 targeted profile statistic with optional one-sided candidate amplitude.

    The one-sided variant is a diagnostic for polarity equivalence; it is not used to
    rewrite historical V5 results.
    """
    from .benchmark_v4 import _preinstrument
    from .instrument import simulate_instrument, calibrated_dynamic_basis
    from .core import continuum_remove
    pr=profile or SpectrographProfile()
    pre,t,a,c,_,_=_preinstrument(seed,n_frames,n_bands,float(weak_amplitude),modulation_depth,duration_s)
    obs,meta=simulate_instrument(pre,seed=seed+700000,profile=pr); good=~meta['bad_pixel_mask']
    btrue=calibrated_dynamic_basis(t,c,modulation_depth,pr)
    cweak=c[1:2] if shift is None else np.roll(c[1:2],int(shift),axis=1)
    bweak=calibrated_dynamic_basis(t[1:2],cweak,modulation_depth,pr)[0]
    def prep2(x):
        y=continuum_remove(np.asarray(x,dtype=np.float64),2); return y-y.mean(axis=0,keepdims=True)
    y=prep2(obs)[:,good].reshape(-1)
    svec=prep2(btrue[0])[:,good].reshape(-1)
    xvec=prep2(bweak)[:,good].reshape(-1)
    yr=_residualize(y,svec); xr=_residualize(xvec,svec)
    den=float(xr@xr); rss0=float(yr@yr)
    beta=float((xr@yr)/max(den,64*_EPS))
    beta_used=max(0.0,beta) if positive_candidate else beta
    res=yr-beta_used*xr; rss1=float(res@res)
    stat=float(max(0.0,(rss0-rss1)/max(rss0,np.finfo(np.float64).tiny)))
    return {'stat':stat,'candidate_beta_unconstrained':beta,'candidate_beta_used':beta_used,'positive_candidate':bool(positive_candidate),'shift':shift}


def polarity_quotient_gate(*,calibration_seeds=range(1000,1200),evaluation_seeds=range(2000,2100),alpha:float=0.05)->dict:
    from .validation_v5 import upper_tail_threshold
    cal=np.asarray([profile_improvement_stat(int(s),0.0,positive_candidate=True)['stat'] for s in calibration_seeds])
    threshold=upper_tail_threshold(cal,float(alpha))
    rows={}
    for name,shift in [('correct',None),('shift_19',19),('shift_8',8),('shift_53',53),('shift_56',56)]:
        vals=[]; betas=[]
        for s in evaluation_seeds:
            r=profile_improvement_stat(int(s),0.06,shift,positive_candidate=True); vals.append(r['stat']); betas.append(r['candidate_beta_unconstrained'])
        v=np.asarray(vals); b=np.asarray(betas)
        rows[name]={'shift':shift,'alert_rate':float(np.mean(v>threshold)),'mean_stat':float(v.mean()),'negative_unconstrained_beta_rate':float(np.mean(b<0))}
    return {'schema':'PHASENAV_TELESCOPE_POLARITY_QUOTIENT_GATE_V6','alpha':float(alpha),'threshold':float(threshold),'calibration_n':len(list(calibration_seeds)),'evaluation_n':len(list(evaluation_seeds)),'rows':rows}
