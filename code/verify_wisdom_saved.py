#!/usr/bin/env python3
"""Audit archived WISDOM products; does not refit original cubes or MGE models."""
import argparse, csv, json, hashlib, sys, importlib.util
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau, mannwhitneyu

def write(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); root=a.input.resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('phangs_archive',root/'phangs_kappa.py'); ph=importlib.util.module_from_spec(spec); spec.loader.exec_module(ph)
    # ECSV: radius explicitly kpc, velocity km/s; parse the actual named columns.
    with (root/'phangs_rotation_curves.txt').open() as f: lines=[l for l in f if not l.startswith('#') and l.strip()]
    assert lines[0].split()[:3]==['obj','radius','Vrot']
    t=np.genfromtxt(lines,names=True,dtype=None,encoding='utf8'); phangs={}
    for g in np.unique(t['obj']):
        s=t[t['obj']==g]; R=s['radius']*1000; V=s['Vrot']; good=np.isfinite(R)&np.isfinite(V)&(R>0)&(V>0); R,V=R[good],V[good]; ix=np.argsort(R); R,V=R[ix],V[ix]
        if len(R)>=3: phangs[g]=(R,ph.kappa_from_curve(R,V))
    stats=[]; comp=[]; strict=[]; models=[]; profiles={}; medkeys=['Qg','QT','Qstar','QT_mid','Qstar_mid','sigma','Sigma','kappa','h_g','Sigstar_frac'];
    for f in sorted(root.glob('toomre_clean_NGC*_spaxels.npz')):
        g=f.name.split('_')[2]; base=f'toomre_clean_{g}'; j=json.loads((root/(base+'.json')).read_text()); d=np.load(f); m=np.load(root/(base+'_maps.npz')); b=np.load(root/'robust_inner_beam'/f.name); mask=m['mask']; q=d['Qg']; R=d['R']; k=d['kappa']; sig=d['sigma']; S=d['Sigma']; calc=sig*k/(np.pi*0.004301*S); n=len(q); assert n==j['N_spax']==mask.sum(); assert np.all((R>j['R_soi'])&(R<=j['R_disc'])); assert np.allclose(q,calc,rtol=1e-12,atol=0); assert all(np.array_equal(m[x][mask],d[x]) for x in ['R','Qg','sigma','Sigma','kappa']); cut=R>max(j['R_soi'],j['beam_fwhm_pc']); assert np.array_equal(q[cut],b['Qg']); assert np.array_equal(R[cut],b['R']); ne=n*j['pixel_pc']**2/(np.pi/(4*np.log(2))*j['beam_fwhm_pc']**2); assert np.isclose(ne,j['N_eff']); v=np.var(np.log(q)); x=np.log(k); y=np.log(S/sig); vk=np.var(x); vt=np.var(y); c=-2*np.cov(x,y,ddof=0)[0,1]; assert np.isclose(v,vk+vt+c,rtol=1e-12); assert all(np.isclose(np.median(d[key]),j['medians'][key]['median']) for key in medkeys)
        stats.append(dict(galaxy=g,N=n,N_eff=ne,R_soi=j['R_soi'],R_disc=j['R_disc'],max_Q_relative_error=float(np.max(abs(calc/q-1))),**{f'median_{key}':float(np.median(d[key])) for key in medkeys},Q_below_1=float(np.mean(q<1)),Q_inner_beam=float(np.median(q[cut])),inner_change_percent=float(100*(np.median(q[cut])/np.median(q)-1)),var_lnQg=v,kappa_share=vk/v,Tpeak_proxy_share=vt/v,cov_share=c/v,**{f'tau_Qg_{key}':float(kendalltau(q,d[key]).statistic) for key in ['kappa','sigma','Sigma']}))
        r,kp=ph.etg_profile(R,k); z=np.load(root/(base+'_kappa150.npz')); k150=ph.kappa_from_curve(z['R'],z['V150']); assert np.allclose(k150,z['kappa150'],equal_nan=True); profiles[g]=(r,kp,z['R'],k150,j['R_disc']); lo=max(150,j['R_soi']); hi=j['R_disc']; kp0=np.array([ph.curve_median_in(*z0,lo,hi)[0] for z0 in phangs.values()]); kp0=kp0[np.isfinite(kp0)]; en,nn=ph.curve_median_in(r,kp,lo,hi); em,nm=ph.curve_median_in(z['R'],k150,lo,hi); comp.append(dict(galaxy=g,lo=lo,hi=hi,N_PHANGS=len(kp0),N_grid_native=nn,N_grid_150=nm,kappa_PHANGS=np.median(kp0),kappa_native=en,kappa_150=em,ratio_native=en/np.median(kp0),ratio_150=em/np.median(kp0),frac_native=np.mean(kp0<en),frac_150=np.mean(kp0<em)))
        fm=np.load(root/f'forward_model_{g}_spaxels.npz'); fj=json.loads((root/f'forward_model_{g}.json').read_text())['smearing']; assert np.array_equal(fm['R'],R); q_match=float(np.max(abs(fm['Qg']/q-1))); qfm=np.nanmedian(fm['Qg_fm']); assert np.isclose(qfm,fj['median_Qg_fm']); models.append(dict(galaxy=g,median_Qg_fm=qfm,max_fiducial_Q_relative_difference=q_match,N_finite=int(np.isfinite(fm['Qg_fm']).sum()),fraction_below_1=np.mean(fm['Qg_fm'][np.isfinite(fm['Qg_fm'])]<1),fraction_below_1_all_fiducial=np.mean(fm['Qg_fm']<1),fraction_unresolved_reported=fj['frac_unresolved'],median_sigma_obs=np.nanmedian(fm['sigma_obs']),median_sigma_int=np.nanmedian(fm['sigma_int'])))
        # Sensitivity: require identical grid points for native, 150 pc and every accepted comparison curve. No extrapolation.
        for lower in (150,300):
            grid=np.geomspace(max(lower,j['R_soi']),hi,25) if hi>max(lower,j['R_soi']) else np.array([])
            grid=grid[(grid>=max(r.min(),z['R'].min()))&(grid<=min(r.max(),z['R'].max()))]
            if len(grid)<2: continue
            def med(rr,kk):
                ok=np.isfinite(kk)&(kk>0); rr,kk=rr[ok],kk[ok]
                if len(rr)<2 or grid.min()<rr.min() or grid.max()>rr.max(): return np.nan
                return np.median(np.exp(np.interp(np.log(grid),np.log(rr),np.log(kk))))
            pp=np.array([med(*v0) for v0 in phangs.values()]); pp=pp[np.isfinite(pp)]; a0=med(r,kp); a1=med(z['R'],k150)
            if len(pp): strict.append(dict(galaxy=g,lower_cut_pc=lower,grid_min=grid.min(),grid_max=grid.max(),N_grid=len(grid),N_PHANGS=len(pp),ratio_native=a0/np.median(pp),ratio_150=a1/np.median(pp)))
    # Reproduce archived per-galaxy comparison with six-significant-digit CSV tolerance.
    for name,col,src in [('phangs_kappa_comparison.csv','ratio','ratio_native'),('phangs_kappa_comparison_150pc.csv','ratio','ratio_150')]:
        ref={x['galaxy']:float(x[col]) for x in csv.DictReader((root/name).open())}
        for row in comp: assert np.isclose(row[src],ref[row['galaxy']],rtol=5e-6), (name,row,ref[row['galaxy']])
    fixed=[]
    for lo,hi in [(150,500),(150,450),(300,450)]:
        for cover in (0.9,1.0):
            ee={g:ph.curve_median_in(r,k,lo,hi,min_cover=cover)[0] for g,(r,k,_,__,rd) in profiles.items() if cover<1 or rd>=hi}; ee={g:v for g,v in ee.items() if np.isfinite(v)}; pp=[ph.curve_median_in(*v,lo,hi,min_cover=cover)[0] for v in phangs.values()]; pp=np.array(pp); pp=pp[np.isfinite(pp)]; e=np.array(list(ee.values())); fixed.append(dict(lo=lo,hi=hi,coverage=cover,ETGs=';'.join(ee),N_ETG=len(e),N_PHANGS=len(pp),ratio=np.median(e)/np.median(pp) if len(e) and len(pp) else np.nan,p=mannwhitneyu(e,pp,alternative='greater').pvalue if len(e)>=3 and len(pp) else np.nan))
    for name,rows in [('spaxel_audit.csv',stats),('phangs_reproduction.csv',comp),('phangs_identical_grid.csv',strict),('fixed_window_sensitivity.csv',fixed),('forward_model_audit.csv',models)]: write(out/name,rows)
    manifest=dict(scope='archived products only; Tpeak proportional proxy from Sigma/sigma; no raw cube or MGE rerun',N_PHANGS=len(phangs),N_spax=sum(s['N'] for s in stats),python=sys.version,numpy=np.__version__,inputs={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(root.rglob('*')) if f.is_file() and f.suffix in ['.npz','.json','.txt','.csv','.py']}); (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print('PASS',manifest['N_spax'],manifest['N_PHANGS'])
if __name__=='__main__': main()
