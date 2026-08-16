from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class SpectralDataContract:
    flux: np.ndarray
    wavelength: np.ndarray
    variance: np.ndarray|None=None
    bad_pixel_mask: np.ndarray|None=None
    timestamps: np.ndarray|None=None
    instrument: str|None=None
    provenance: dict|None=None
    def validate(self):
        f=np.asarray(self.flux,dtype=np.float64); w=np.asarray(self.wavelength,dtype=np.float64)
        if f.ndim not in (2,3): raise ValueError('flux must be [T,B] or [N,T,B]')
        if w.ndim!=1 or w.size!=f.shape[-1]: raise ValueError('wavelength must match band axis')
        if not np.all(np.isfinite(f)) or not np.all(np.isfinite(w)): raise ValueError('non-finite flux/wavelength')
        if self.variance is not None:
            v=np.asarray(self.variance,dtype=np.float64)
            if v.shape not in (f.shape,(f.shape[-1],)): raise ValueError('variance shape mismatch')
            if np.any(v<=0) or not np.all(np.isfinite(v)): raise ValueError('invalid variance')
        if self.bad_pixel_mask is not None and np.asarray(self.bad_pixel_mask,dtype=bool).shape!=(f.shape[-1],): raise ValueError('bad-pixel mask mismatch')
        if self.timestamps is not None and np.asarray(self.timestamps).shape!=(f.shape[-2],): raise ValueError('timestamps mismatch')
        return self
    @property
    def noise_model_status(self): return 'KNOWN_OR_PROVIDED' if self.variance is not None else 'ESTIMATED'

def load_fits_contract(path:str|Path,*,flux_hdu=0,wavelength=None,variance_hdu=None,mask_hdu=None,instrument=None):
    try: from astropy.io import fits
    except Exception as exc: raise RuntimeError('FITS loading requires optional astropy') from exc
    p=Path(path)
    with fits.open(p,memmap=True) as hdul:
        flux=np.asarray(hdul[flux_hdu].data,dtype=np.float64)
        variance=np.asarray(hdul[variance_hdu].data,dtype=np.float64) if variance_hdu is not None else None
        mask=np.asarray(hdul[mask_hdu].data,dtype=bool) if mask_hdu is not None else None
        if wavelength is None:
            hdr=hdul[flux_hdu].header; n=flux.shape[-1]
            crval=float(hdr.get('CRVAL1',0.0)); cdelt=float(hdr.get('CDELT1',hdr.get('CD1_1',1.0))); crpix=float(hdr.get('CRPIX1',1.0))
            pix=np.arange(n,dtype=np.float64)+1.0; wavelength=crval+(pix-crpix)*cdelt
    return SpectralDataContract(flux,wavelength,variance,mask,instrument=instrument,provenance={'path':str(p)}).validate()
