#!/usr/bin/env python3
"""Reproduce archived median sampling errors; fixed-observable potential-scale sensitivity.
Does not reconstruct MGE Monte Carlo draws or infer total systematic uncertainties.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    a=p.parse_args(); root=a.input.resolve(); a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root)); from toomre_corrections import beam_corrected_median, half_spread, GALAXY_PARAMS
    rows=[]; scales=[]
    for g,p in GALAXY_PARAMS.items():
        stem=root/f'toomre_clean_{g}'; j=json.loads(stem.with_suffix('.json').read_text()); d=np.load(str(stem)+'_spaxels.npz'); m=np.load(str(stem)+'_maps.npz')
        R=m['R']; mask=(np.isfinite(R)&(R>p['R_soi'])&(R<=p['R_disc']))
        for key in ('sigma','Sigma','kappa','Qg'): mask &= np.isfinite(m[key]) & (m[key]>0)
        assert np.array_equal(mask,m['mask']),g
        for key,ref in j['medians'].items():
            med,err=beam_corrected_median(d[key],j['N_eff']); spread=half_spread(d[key]);
            assert np.allclose([med,err,spread],[ref['median'],ref['err'],ref['half_spread']],rtol=1e-10,atol=1e-12,equal_nan=True),(g,key,err,ref)
            rows.append(dict(galaxy=g,quantity=key,median=med,bootstrap_error=err,archived_error=ref['err'],half_spread=spread))
        q=d['Qg']; kerr=d['kappa_err']; k=d['kappa']; good=np.isfinite(kerr)&(kerr>=0)&(k>0); frac=np.median(kerr[good]/k[good]) if good.any() else np.nan
        # uniform rescaling of the entire model potential, not a confidence interval
        scales.append(dict(galaxy=g,median_fractional_kappa_error=frac,N_finite_kappa_error=good.sum(),median_Q_nominal=np.median(q),median_Q_at_0p7_mass=np.median(q)*np.sqrt(.7),median_Q_at_1p3_mass=np.median(q)*np.sqrt(1.3),mass_factor_for_median_Q1=1/np.median(q)**2))
    for name,data in [('bootstrap_audit.csv',rows),('potential_scale_sensitivity.csv',scales)]:
        with (a.out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(f'PASS: {len(rows)} median/spread/bootstrap checks and seven full-frame mask checks')
if __name__=='__main__': main()
