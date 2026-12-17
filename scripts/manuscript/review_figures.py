#!/usr/bin/env python3
"""Figures 1, 2 and 4 and Figs. S4, S5 and S7 of the PNAS review manuscript (AgRichter_first_pass.tex).

    python3 scripts/manuscript/review_figures.py

Writes results/figure1_categories.png, figure2_categories.png, figure4_observed.png,
figureS4_observed_trends.png, figureS5_categories.png and figureS7_potatoes.png. The four global envelopes
are cached in results/cache/review/ (rebuilt on every run). Needs results/historical_events_computed.csv
(step0_event_points.py) and the Laki and El Nino footprint sensitivities (scripts/audit/), SPAM 2020 and
the USDA PSD files.

Events are grouped as historical analogues, whole-country scenarios and El Nino 2015-16. Figure 4 compares
2020 exposure with observed annual world shortfalls relative to a 1960-2025 trend; Fig. S4 repeats the
shortfalls for three trend forms; Fig. S5 scales each point by loss fractions 1, 0.5 and 0.25; Fig. S7 is
the separate potato example in tonnes.

Provenance: written by ChatGPT for the Dec 2026 PNAS review (AgRichter-review/audit/v2r2/review_figures.py),
moved into the repository by Claude with the paths changed to results/; the plotting is unchanged.
"""
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd
root = Path(__file__).resolve().parents[2]
os.chdir(root)
sys.path.insert(0, str(root))
cache = root / 'results/cache/review'
cache.mkdir(parents=True, exist_ok=True)
from agrichter.workflow import calculate_envelope

# --- Step 1. Global H-P envelope and USDA buffers for each crop, cached as .npz.
# A = disrupted harvested area (km2, one shared grid for both bounds), up/lo = upper/lower bound production
# (kcal), one/three/stock = 1-month supply, 3-month supply and total ending stocks (kcal, 2019-2021 USDA means).
crops = ['allgrain', 'wheat', 'maize', 'rice']
for crop in crops:
    env, cfg, gm = calculate_envelope(crop)
    th = cfg.get_thresholds()
    print(crop, th, flush=True)
    np.savez(cache / (crop + '.npz'), A=env['disruption_areas'], up=env['upper_bound_production'],
             lo=env['lower_bound_production'], one=th['1 Month'], three=th['3 Months'], stock=th['Total Stocks'])
    del gm, env, cfg

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
from agrichter.data.usda_wide import load_usda_wide
out=root/'results'
out.mkdir(exist_ok=True)
navy='#12385b'; teal='#007970'; rust='#b54b16'; fill='#d4e7f5'; gray='#647680'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':navy,'axes.labelcolor':navy,'axes.edgecolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.right':False,'axes.spines.top':False,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlepad':10,'mathtext.default':'regular'})
def save(fig,name):
    """Write fig to results/<name>.png (260 dpi) and close it."""
    fig.savefig(out/(name+'.png'),bbox_inches='tight',pad_inches=.12,dpi=260,facecolor='white')
    plt.close(fig)
# --- Step 2. Event groups. hist = historical analogues, enso = El Nino 2015-16, ct = whole-country scenarios.
# PotatoFamine is left out of the grain figures on purpose: the manuscript treats it in tonnes in Fig. S7.
hist='GreatFamine Laki1783 NoSummer Drought18761878 SovietFamine1921 DustBowl ChineseFamine1960 NorthKorea1990s MillenniumDrought SahelDrought2010'.split()
enso='ENSO2015_2016'
ct='Solomon Vanuatu EastTimor Liberia Haiti Yemen SierraLeone Laos Syria Ethiopia Bangladesh'.split()
ids=hist+[enso]+ct
labels=dict(zip(ids,'Great Famine, 1315–17|Laki eruption, 1783–84|Year Without a Summer, 1816|Great Drought, 1876–78|Soviet famine, 1921–22|US Dust Bowl, 1930s|Chinese famine, 1959–61|North Korean famine, 1990s|Millennium Drought, 2001–09|Sahel drought, 2010|El Niño, 2015–16|Solomon Islands|Vanuatu|Timor-Leste|Liberia|Haiti|Yemen|Sierra Leone|Laos|Syria|Ethiopia|Bangladesh'.split('|')))
# Event points from step0_event_points.py: 2020 exposure at loss fraction 1 (not observed losses)
raw=pd.read_csv(root/'results/historical_events_computed.csv')
assert set(raw.event_name)==set(ids+['PotatoFamine'])
sets=[(hist,navy,'o','Historical analogue'),(ct,teal,'s','Country scenario'),([enso],rust,'D','El Niño, 2015–16')]
def style(i):
    """(colour, marker) of the group that event i belongs to."""
    return next((c,m) for group,c,m,_ in sets if i in group)
keys=[Line2D([],[],marker=m,color=c,ls='',ms=8,label=l) for _,c,m,l in sets]
def get(crop):
    """Event rows for one crop with positive exposure, indexed by event_name (PotatoFamine excluded)."""
    return raw[(raw.crop_type==crop)&(raw.production_loss_kcal>0)&(raw.event_name.isin(ids))].set_index('event_name')
d=get('allgrain')
assert len(d)==22   # all 22 grain events have all-grain exposure

# --- Figure 1: M_D of each event. For Laki and El Nino the filled marker is the source-traced footprint
# that the paper plots and the open marker is the original workbook (catalogue) footprint.
fig,axes=plt.subplots(1,2,figsize=(13.8,7.4),layout='constrained')
for ax,group,ttl in zip(axes,[hist+[enso],ct],['A   Historical analogues and El Niño','B   Whole-country scenarios']):
    ax.set_title(ttl,fontsize=14)
    for j,i in enumerate(group):
        c,m=style(i);v=d.loc[i].magnitude_MD
        ax.hlines(j,0,v,color='#c6d6e2',lw=1.8)
        if i in ['Laki1783',enso]:
            a=pd.read_csv(root/'results'/('laki_footprint_sensitivity.csv' if i!=enso else 'enso2015_footprint_sensitivity.csv'))
            w=a.query("crop=='allgrain' and variant=='workbook'").iloc[0].magnitude
            ax.plot([v,w],[j,j],c=c,lw=2)
            ax.scatter(w,j,s=75,marker=m,facecolor='white',edgecolor=c,lw=1.6,zorder=4)
        ax.scatter(v,j,s=78,color=c,marker=m,zorder=5)
        ax.text(7.35,j,f'{v:.2f}',ha='right',va='center',color=c,fontsize=11)
    ax.set(yticks=range(11),yticklabels=[labels[i] for i in group],xlim=(0,7.45),ylim=(10.6,-.6),xticks=range(7),xlabel=r'Disruption magnitude, $M_D$')
    ax.tick_params(axis='y',length=0,pad=8)
    ax.grid(axis='x',alpha=.22)
    ax.spines['left'].set_visible(False)
save(fig,'figure1_categories')
def points(ax,e,scale=1,size=54):
    """Scatter events e at (M_D, kcal x scale), styled by group."""
    for group,c,m,l in sets:
        t=e.loc[e.index.isin(group)]
        ax.scatter(t.magnitude_MD,t.production_loss_kcal*scale,c=c,marker=m,s=size,lw=.65,edgecolor='white',zorder=6)
def band(ax,a,scale=1):
    """Shade the envelope between the lower and upper bounds of cache a (x = log10 area = M_D)."""
    x=np.log10(a['A'])
    ax.fill_between(x,a['lo']*scale,a['up']*scale,color=fill,zorder=0)
    for k in ['lo','up']:ax.plot(x,a[k]*scale,color=navy,lw=1.5)
def levels(ax,values,stocks=True):
    """Horizontal buffer lines: 1 month, 3 months, ending stocks (as many as values gives)."""
    for v,c,ls in zip(values,[teal,rust,'#763b93'],[':', '--','-.']):
        ax.axhline(v,color=c,ls=ls,lw=1.6,zorder=2)
ref=[Line2D([],[],color=c,ls=ls,lw=2,label=l) for c,ls,l in zip([teal,rust,'#763b93'],[':','--','-.'],['One month','Three months','Ending stocks'])]
# --- Figure 2: envelopes for all grains (top) and wheat, maize, rice, with event points and supply lines.
# n = events with positive exposure for each crop (asserted so a dropped footprint stops the run).
fig=plt.figure(figsize=(11.6,9))
gs=fig.add_gridspec(2,3,height_ratios=[1.4,1],hspace=.32,wspace=.13)
for j,(crop,title,n) in enumerate(zip(crops,['A   All grains','B   Wheat','C   Maize','D   Rice'],[22,15,20,19])):
    ax=fig.add_subplot(gs[0,:] if not j else gs[1,j-1])
    a=np.load(cache/(crop+'.npz'))
    e=get(crop)
    assert len(e)==n
    # every event must lie inside its crop's envelope (between the bounds at its own area)
    for k,sign in [('lo',1),('up',-1)]:
        val=np.interp(e.harvest_area_km2,a['A'],a[k])
        assert (sign*(e.production_loss_kcal-val)>=-1e-6*val).all(),(crop,k)
    band(ax,a);points(ax,e,size=70 if not j else 43)
    levels(ax,[a['one'],a['three']])
    ax.set(xlim=(0,7),ylim=(1e8,3e16),yscale='log',xticks=range(8),yticks=10.**np.arange(8,17,2))
    ax.set_title(title)
    if j>1:ax.tick_params(labelleft=False)
    if not j:
        ax.legend(handles=keys,loc='upper left',frameon=False,bbox_to_anchor=(0,.79))
        for key,txt,dx,dy in [('Drought18761878','Great Drought',-100,9),('ChineseFamine1960','China',33,-37),('NorthKorea1990s','North Korea',-106,24),('Solomon','Solomon Islands',15,0),('Vanuatu','Vanuatu',15,-6),(enso,'El Niño',35,-48)]:
            r=e.loc[key]
            ax.annotate(txt,(r.magnitude_MD,r.production_loss_kcal),xytext=(dx,dy),textcoords='offset points',va='center',arrowprops=dict(arrowstyle='-',color=gray),zorder=7)
        for k,l,c in [('one','One month',teal),('three','Three months',rust)]:
            ax.text(.1,a[k]*1.16,l,color=c,fontsize=10)
fig.supylabel('Grain production exposed (kcal)',x=.036)
fig.supxlabel(r'Disruption magnitude, $M_D$',y=.035)
save(fig,'figure2_categories')
# --- Figure 4 and Fig. S4: all-grain exposure as a share of SPAM 2020 world production, beside observed
# world shortfalls (USDA PSD Allgrain, 1960-2025) relative to a fitted trend.
A=np.load(cache/'allgrain.npz')
world=A['up'].max()   # SPAM 2020 world all-grain production (kcal): the envelope's end point
t=np.array([A[k] for k in ['one','three','stock']])
def worldseries(name):
    """USDA PSD world Allgrain series by marketing-year start (1000 MT)."""
    z=load_usda_wide(name)
    return z[(z.Commodity=='Allgrain')&(z.Country=='World')].set_index('Year').Value.sort_index()
y=worldseries('production')
assert list(y.index)==list(range(1960,2026))
C,S=[worldseries(k).loc[2019:2021].mean() for k in ['consumption','endingstocks']]
base=np.array([C/12,C/4,S])   # the same three buffers, in 1000 MT (for panel B, relative to trend)
x=np.arange(len(y))
# trend forms: linear (Fig. 4 and Fig. S4A), quadratic (S4B), log-linear (S4C)
trends=[np.polyval(np.polyfit(x,y,1),x),np.polyval(np.polyfit(x,y,2),x),np.exp(np.polyval(np.polyfit(x,np.log(y),1),x))]
def loss(fit):
    """Shortfall below the fitted trend, % of the fitted value (0 in years above trend)."""
    return np.maximum(0,100*(1-y.values/fit))
f=trends[0];s=loss(f)
assert sum(s>0)==32 and round(s.max(),1)==12.2   # guards the numbers quoted in the caption and the 2002 label
fig,(ax,b)=plt.subplots(1,2,figsize=(13,6.5),gridspec_kw={'width_ratios':[1.35,1]})
fig.subplots_adjust(wspace=.25,bottom=.25)
ax.set_title('A   Harvest exposed in 2020')
b.set_title('B   Annual shortfall relative to trend')
x0=np.log10(A['A'])
# M_D range in which location alone decides whether a disruption exceeds total stocks (grey band)
left,right=[np.interp(t[2],A[k],x0) for k in ['up','lo']]
ax.axvspan(left,right,color='#e7e8e9',zorder=-1)
band(ax,A,100/world)
ax.fill_between(x0,np.maximum(t[2],A['lo'])*100/world,A['up']*100/world,where=A['up']>t[2],color='#f2b18d',alpha=.83)
points(ax,d[d.magnitude_MD>=4.8],100/world,65)
levels(ax,t*100/world)
levels(b,base*100/f[-1])   # buffers as % of the 2025 trend value, the same unit as the bars
ax.set(xlim=(4.76,6.94),ylim=(.15,135),yscale='log',xlabel=r'Disruption magnitude, $M_D$',ylabel='Share of 2020 production (%)')
ax.set_yticks([.2,.5,1,2,5,10,20,50,100],['0.2','0.5','1','2','5','10','20','50','100'])
for i,l,xy in [('Drought18761878','Great Drought',(6.05,79)),('ChineseFamine1960','China',(5.15,17)),('Laki1783','Laki',(5.19,12.8)),(enso,'El Niño',(6.30,2.0))]:
    r=d.loc[i]
    ax.annotate(l,(r.magnitude_MD,r.production_loss_kcal*100/world),xytext=xy,arrowprops=dict(arrowstyle='-',color=gray),fontsize=10)

b.bar(y.index,s,width=.85,color=navy)
b.set(xlim=(1959,2026),ylim=(0,32),xlabel='Year',ylabel='Share of fitted production (%)')
b.annotate('2002   12.2%',(2002,s.max()),xytext=(1985,16),arrowprops=dict(arrowstyle='-',color=gray))
fig.legend(handles=keys+ref,ncol=3,loc='lower center',frameon=False)
save(fig,'figure4_observed')
# Fig. S4: the shortfalls under the three trend forms; none reaches the 3-month buffer (asserted)
fig,axs=plt.subplots(3,1,figsize=(10,7.1),sharex=True)
fig.subplots_adjust(hspace=.44,bottom=.16)
for ax,u,label in zip(axs,trends,['A   Linear','B   Quadratic','C   Log-linear']):
    z=loss(u);h=base[1:]*100/u[-1]
    assert z.max()<h.min()
    ax.bar(y.index,z,color=navy,width=.84)
    ax.set_title(label,fontsize=12,pad=5)
    ax.set(xlim=(1959,2026),ylim=(0,32),yticks=[0,10,20,30])
    for v,key in zip(h,ref[1:]):ax.axhline(v,color=key.get_color(),ls=key.get_linestyle(),lw=1.6)
    idx=z.argmax()
    ax.text(y.index[idx]+1,z[idx]+1,f'{y.index[idx]}   {z.max():.1f}%',fontsize=10)
    print(label,y.index[idx],z.max(),h)
fig.supylabel('Shortfall relative to fitted production (%)',x=.045)
fig.legend(handles=ref[1:],loc='lower center',frameon=False,ncol=2)
axs[-1].set_xlabel('Year')
save(fig,'figureS4_observed_trends')
# Fig. S5: each event at loss fractions 1, 0.5 and 0.25 with M_D held fixed (points move straight down),
# and the bounds scaled the same way
fig,ax=plt.subplots(figsize=(10.4,6.3))
fig.subplots_adjust(bottom=.25)
band(ax,A)
levels(ax,t)
for i,r in d.iterrows():
    c,m=style(i);xv=r.magnitude_MD;v=r.production_loss_kcal
    ax.plot([xv,xv],[v/4,v],c=gray,lw=1)
    for q in (1,.5,.25):
        ax.scatter(xv,v*q,s=48 if q==1 else 25,marker=m,facecolor=c if q==1 else 'white',edgecolor=c,lw=1,zorder=5)
for q,ls in [(.5,'--'),(.25,':')]:
    for k in ['lo','up']: ax.plot(x0,A[k]*q,ls=ls,color=navy,lw=1.3)
ax.set(yscale='log',xlim=(0,7),ylim=(1e8,2e16),xlabel=r'Disruption magnitude, $M_D$',ylabel='Grain production lost (kcal)')
fig.legend(handles=keys+ref,ncol=3,loc='lower center',frameon=False)
save(fig,'figureS5_categories')

# Separate potato example in physical units. Compare the original 14-country list and Ireland.
from agrichter.core.config import Config
_paths=Config(crop_type='allgrain',root_dir=root).get_file_paths()
spam_files={'P':_paths['production'],'H':_paths['harvest_area']}
def potato(letter):
    """POTA_A column of the SPAM P or H table, indexed by grid_code (tonnes or hectares)."""
    file=spam_files[letter]
    u=pd.read_csv(file,usecols=['grid_code','ADM0_NAME','POTA_A'],encoding='utf-8-sig')
    assert u.grid_code.is_unique
    return u.set_index('grid_code')
p=potato('P');h=potato('H')
print('unpaired',p.loc[~p.index.isin(h.index),'POTA_A'].sum(),h.loc[~h.index.isin(p.index),'POTA_A'].sum())
# g: one row per cell with potato area (ha, POTA_A) and production (t, tons)
g=h.join(p.POTA_A.rename('tons'),how='inner')
print('omitted zero area',g.tons[g.POTA_A<=0].sum(),g.POTA_A.isna().sum(),g.tons.isna().sum())
g=g[g.POTA_A>0].copy()
places=pd.read_csv(root/'ancillary/event_footprints_v1.csv').query("event_id=='PotatoFamine'").workbook_name.tolist()
places=[n if n!='United Kingdom' else 'United Kingdom of Great Britain and Northern Ireland' for n in places]
assert set(places)-set(g.ADM0_NAME)=={'Liechtenstein'}
print('missing',set(places)-set(g.ADM0_NAME),[n for n in g.ADM0_NAME.unique() if 'Kingdom' in str(n)])
g['area']=g.POTA_A/100   # ha -> km2
g['yield']=g.tons/g.area
print('world',g.area.sum(),g.tons.sum())
for name,group in [('European footprint',places),('Ireland',['Ireland'])]:
    tpot=g[g.ADM0_NAME.isin(group)]
    print(name,tpot.area.sum(),tpot.tons.sum(),np.log10(tpot.area.sum()),100*tpot.tons.sum()/g.tons.sum())

fig,ax=plt.subplots(figsize=(9,5.7))
grid=np.geomspace(1,g.area.sum(),1800)
# potato envelope: cells sorted by yield, descending (upper bound) then ascending (lower bound)
for asc in [False,True]:
    z=g.sort_values('yield',ascending=asc)
    curve=np.interp(grid,np.r_[0,z.area.cumsum()],np.r_[0,z.tons.cumsum()])
    ax.plot(np.log10(grid),curve/1e6,c=navy,lw=1.8)
    if asc:ax.fill_between(np.log10(grid),curve/1e6,upper/1e6,color=fill,zorder=0)
    else:upper=curve
    for group in [places,['Ireland']]:
        sub=g[g.ADM0_NAME.isin(group)]
        lim=np.interp(sub.area.sum(),np.r_[0,z.area.cumsum()],np.r_[0,z.tons.cumsum()])
        assert (sub.tons.sum()>=lim if asc else sub.tons.sum()<=lim)
for name,group,c,offset in [('European comparison area',places,navy,(-168,24)),('Ireland alone',['Ireland'],teal,(-98,37))]:
    sub=g[g.ADM0_NAME.isin(group)]
    xy=(np.log10(sub.area.sum()),sub.tons.sum()/1e6)
    ax.scatter(*xy,s=80,color=c,zorder=5)
    ax.annotate(name,xy,xytext=offset,textcoords='offset points',arrowprops=dict(arrowstyle='-',color=c),color=c,fontsize=12)
ax.set(xlabel=r'Disruption magnitude for potatoes, $M_D$',ylabel='Potato production exposed (million metric tons)',yscale='log',xlim=(0,5.45),ylim=(1e-4,850))
save(fig,'figureS7_potatoes')
