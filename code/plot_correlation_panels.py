#!/usr/bin/env python3
"""Recreate the seven updated Figure-5-style plots from archived accepted spaxels.
The plotted uncertainties are unadjusted paired-spaxel bootstrap standard
 deviations, not uncertainties for independent beams. Default settings match
 the updated correlation PDFs (200 draws, seed 0, rasterized markers at 300 dpi).
"""
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator, AutoMinorLocator
from scipy.stats import kendalltau

FILENAMES = {
    'NGC0383': 'Combined_correlation_plot ngc0383 full.pdf',
    'NGC0524': 'Combined_correlation_plot_full_ngc0524.pdf',
    'NGC1574': 'Combined_correlation_plot ngc1574 full.pdf',
    'NGC3607': 'Combined_correlation_plot full ngc3607.pdf',
    'NGC4429': 'Combined_correlation_plot ngc4429 full.pdf',
    'NGC4435': 'Combined_correlation_plot full ngc4435.pdf',
    'NGC4697': 'Combined_correlation_plot ngc4697 full.pdf',
}
LABELS = [("sigma",r"$\sigma_{\mathrm{EW}}$ ($\mathrm{km\,s^{-1}}$)"),
          ("Sigma",r"$\Sigma_{\mathrm{g}}$ ($\mathrm{M_\odot\,pc^{-2}}$)"),
          ("kappa",r"$\kappa$ ($\mathrm{km\,s^{-1}\,pc^{-1}}$)")]

def bootstrap(x, y, draws, seed=0):
    good = np.isfinite(x) & np.isfinite(y)
    x,y = x[good],y[good]
    tau = kendalltau(x,y).statistic
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        i = rng.integers(0,len(x),len(x))
        samples.append(kendalltau(x[i],y[i]).statistic)
    return tau, float(np.nanstd(samples))

def plot(galaxy, root, out, draws):
    with np.load(root/f'toomre_clean_{galaxy}_spaxels.npz', allow_pickle=False) as d:
        R,Q = d['R'].astype(float),d['Qg'].astype(float)
        panels = [(key,d[key].astype(float),label) for key,label in LABELS]
    valid = np.isfinite(R)
    norm = Normalize(vmin=R[valid].min(),vmax=R[valid].max())
    records=[]
    with plt.rc_context({'font.family':'STIXGeneral','mathtext.fontset':'stix',
                         'font.size':13,'axes.linewidth':0.8,'pdf.fonttype':42,
                         'ps.fonttype':42,'text.usetex':False}):
        fig = plt.figure(figsize=(8,3.4))
        left,right,gap = .095,.985,.047
        width = (right-left-2*gap)/3
        first = None
        for j,(key,x,label) in enumerate(panels):
            tau,err = bootstrap(x,Q,draws)
            records.append(dict(galaxy=galaxy,quantity=key,tau=tau,bootstrap_std=err,draws=draws))
            ax = fig.add_axes([left+j*(width+gap),.19,width,.53],sharey=first)
            if first is None: first=ax
            good = valid & np.isfinite(x) & np.isfinite(Q)
            sc = ax.scatter(x[good],Q[good],c=R[good],cmap='inferno',norm=norm,
                            alpha=1,s=4,edgecolors='none',rasterized=True)
            ax.set_xlabel(label,fontsize=13,labelpad=5)
            if j==0: ax.set_ylabel(r'$Q_{\mathrm{g}}$',fontsize=14,labelpad=5)
            ax.text(.5,1.045,rf'$\tau={tau:.2f}\pm {err:.2f}$',transform=ax.transAxes,
                    ha='center',va='bottom',fontsize=13)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
            ax.minorticks_on()
            for kind,length in [('major',4),('minor',2)]:
                ax.tick_params(axis='both',which=kind,direction='in',top=True,bottom=True,
                               left=True,right=True,length=length)
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(axis='both',which='major',labelsize=12.5,pad=3,labelleft=j==0)
            ax.margins(x=.04,y=.05)
        cax=fig.add_axes([.33,.90,.36,.035])
        cb=fig.colorbar(sc,cax=cax,orientation='horizontal')
        cb.ax.xaxis.set_ticks_position('bottom')
        cb.ax.xaxis.set_label_position('top')
        cb.set_label('Galactocentric radius (pc)',fontsize=13,labelpad=3)
        cb.locator=MaxNLocator(nbins=4); cb.update_ticks()
        cb.ax.tick_params(labelsize=12.5,length=3,pad=2)
        fig.savefig(out/FILENAMES[galaxy],dpi=300)
        plt.close(fig)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('inputs'))
    p.add_argument('--out',type=Path,default=Path('figures_reproduced'))
    p.add_argument('--galaxy',choices=list(FILENAMES),nargs='+',default=list(FILENAMES))
    p.add_argument('--draws',type=int,default=200)
    a=p.parse_args()
    if a.draws<2: p.error('--draws must be >= 2')
    a.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for g in a.galaxy:
        rows.extend(plot(g,a.input,a.out,a.draws))
        print('Saved',FILENAMES[g],flush=True)
    with (a.out/'correlation_bootstrap.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__': main()
