from pathlib import Path
import sys,subprocess,io,os
import pandas as pd,numpy as np
root,spam,out=map(Path,sys.argv[1:4])
os.environ.setdefault('MPLCONFIGDIR',str(out))
factor=pd.read_csv(root/'results/kcal_factor_check.csv',index_col=0).kcal_per_g.iloc[:-1]
cols=list(factor.index)
def load(l,t):
    [f]=spam.glob('spam2020*/*/*_'+l+'_T'+t+'.csv')
    with f.open('rb') as h: head=h.readline()
    data=subprocess.check_output(['grep','-a',',SF,',str(f)],env=dict(os.environ,LC_ALL='C'))
    d=pd.read_csv(io.BytesIO(head+data),encoding='utf-8-sig').query("FIPS0=='SF'").set_index('grid_code')
    assert d.index.is_unique
    return d.rename(columns={c[:-1]+t:c for c in cols})
raw={(l,t):load(l,t) for l in 'HPY' for t in 'AIR'}
H,P=raw['H','A'],raw['P','A']
ix=H.index.intersection(P.index)
a=H.loc[ix,cols];p=P.loc[ix,cols];e=p*factor
meta=H.loc[ix,['x','y','ADM1_NAME','ADM2_NAME']]
def ends(a,e,q=.1):
    v=pd.DataFrame(dict(a=a.sum(axis=1),e=e.sum(axis=1)))
    z=v[(v.a>0)&(v.e>0)].copy()
    z['yld']=z.e/z.a
    z=z.sort_values('yld')
    for name,w in [('low',z),('high',z.iloc[::-1])]:
        z[name]=((q*z.a.sum()-w.a.cumsum()+w.a)/w.a).clip(0,1)
    return z,(z.high@z.e)/(z.low@z.e)
z,W=ends(a,e)
def tech(t):
    u=raw['H',t].reindex(ix).fillna(0)
    v=raw['P',t].reindex(ix).fillna(0)
    y=raw['Y',t].reindex(ix).fillna(0)
    s=pd.DataFrame(dict(ha=u.MAIZ_A,t=v.MAIZ_A,output_yield=u.MAIZ_A*y.MAIZ_A)).groupby(meta.ADM1_NAME).sum()
    s['t_ha']=s.t/s.ha
    s['Y_layer']=s.output_yield/s.ha
    return s
T=pd.concat({t:tech(t) for t in 'AIR'})
print(T.loc['A'].round(3));print(T.loc[(['I','R'],['Mpumalanga','Northern Cape','North West','Free State']),:].round(3))
print('zeros',a.sum(axis=1)[e.sum(axis=1)==0].sum(),p.sum(axis=1)[a.sum(axis=1)==0].sum())

for k in ['low','high']:
    w=z[k].reindex(ix,fill_value=0)
    for t in 'IR':
        aa=raw['H',t].reindex(ix).fillna(0)[cols]
        pp=raw['P',t].reindex(ix).fillna(0)[cols]
        print(k,t,w@aa.sum(axis=1),w@(pp*factor).sum(axis=1)/ (w@e.sum(axis=1)),w@aa.MAIZ_A,w@pp.MAIZ_A)
def summary(u,v,q=.1):
    zz,r=ends(u,v,q)
    share=zz.e/zz.e.sum()
    return [q,r,100*(zz.low@share),100*(zz.high@share),1-np.diff(np.r_[0,zz.a.cumsum()/zz.a.sum()])@(share.cumsum()+share.cumsum().shift(fill_value=0))]
test={str(q):summary(a,e,q) for q in [.05,.1,.15,.2,.25]}
for n in ['Mpumalanga','North West','Northern Cape']:
    m=meta.ADM1_NAME!=n
    test['excluding '+n]=summary(a[m],e[m])
for n in [['Mpumalanga','North West'],['Mpumalanga','North West','Northern Cape']]:
    m=~meta.ADM1_NAME.isin(n)
    test['exclude '+' '.join(n)]=summary(a[m],e[m])
for n in ['MAIZ_A','WHEA_A']:
    test[n]=summary(a[[n]],e[[n]])
test['without maize']=summary(a.drop(columns='MAIZ_A'),e.drop(columns='MAIZ_A'))
test['maize uniform yield']=summary(a,e.assign(MAIZ_A=a.MAIZ_A*e.MAIZ_A.sum()/a.MAIZ_A.sum()))
test['mass']=summary(a,p)
for i in [1,10,100]:
    m=a.sum(axis=1)>=i
    test[f'cells >= {i} ha']=summary(a[m],e[m])

assert (H.loc[ix,'ADM1_NAME']==P.loc[ix,'ADM1_NAME']).all()
assert H.loc[ix,['x','y']].equals(P.loc[ix,['x','y']])
sys.path.insert(0,str(root.resolve()))
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2
from agrichter.core.config import Config
env=HPEnvelopeCalculatorV2(Config(crop_type='allgrain',root_dir=root.resolve())).calculate_hp_envelope(p.astype('float32'),a.astype('float32'))
b=.1*float(a.astype('float32').sum().sum())/100
def bound(k):return np.interp(b,env['disruption_areas'],env[k+'_bound_production'])
repo=bound('upper')/bound('lower')
print('repo',repo)
assert abs(repo-103.22246)<.02
print('official comparison')
prov=['Western Cape','Eastern Cape','Northern Cape','Free State','KwaZulu-Natal','Limpopo','Mpumalanga','Gauteng','North West']
# DALRRD Abstract of Agricultural Statistics 2024, Table 8. Commercial production excluding hybrid seed, thousands of tonnes.
cec=pd.DataFrame([[34,93,670,4553,670,200,2775,607,1673],[34,154,674,6909,733,231,3220,627,2718],[38,172,668,7034,761,284,3921,751,2686]],columns=prov,index=['2018/19','2019/20','2020/21']).T
assert np.allclose(cec.sum(),[11275,15300,16315])
for key in [*cec.columns,'three seasons']:
    obs=cec.mean(axis=1) if key=='three seasons' else cec[key]
    scale=(obs/obs.sum())/(T.loc['A'].t/T.loc['A'].t.sum())
    adjusted=e.assign(MAIZ_A=e.MAIZ_A*meta.ADM1_NAME.map(scale))
    assert np.isclose(adjusted.MAIZ_A.sum(),e.MAIZ_A.sum())
    test['province weights '+key]=summary(a,adjusted)

# Table 11, commercial wheat, thousand tonnes, same province order.
wheat=pd.DataFrame([[650,18,263,326,46,120,25,8,79],[1103,26,272,414,48,147,20,8,82],[1260,25,275,360,57,174,28,8,96]],columns=prov,index=['2019','2020','2021']).T
print('sum of rounded provinces vs printed totals 1535,2120,2285',wheat.sum().tolist())
assert np.allclose(wheat.sum(),[1535,2120,2285],atol=3)
w0=p.WHEA_A.groupby(meta.ADM1_NAME).sum()
sw=(wheat.mean(axis=1)/wheat.mean(axis=1).sum())/(w0/w0.sum())
adj_w=e.WHEA_A*meta.ADM1_NAME.map(sw)
both=adjusted.assign(WHEA_A=adj_w)
assert np.allclose(e.sum(),both.sum())
test['wheat province weights only']=summary(a,e.assign(WHEA_A=adj_w))
test['both province weights']=summary(a,both)

tt=pd.DataFrame({k:v for k,v in test.items() if v is not None},index=['fraction','ratio','low_pct','high_pct','Gini']).T
D=T.loc['A'].copy()
D['maize_official_mean_t']=cec.mean(axis=1)*1000
D['wheat_spam_t']=w0
D['wheat_official_mean_t']=wheat.mean(axis=1)*1000
D['wheat_ha']=a.WHEA_A.groupby(meta.ADM1_NAME).sum()
rows=[]
for k in ['low','high']:
    w=z[k].reindex(ix,fill_value=0)
    D[k+'_grain_ha']=(w*a.sum(axis=1)).groupby(meta.ADM1_NAME).sum()
    D[k+'_grain_kcal']=(w*e.sum(axis=1)*1e6).groupby(meta.ADM1_NAME).sum()
    for c in cols:
        rows.append(dict(end=k,crop=c,ha=w@a[c],tonnes=w@p[c],kcal=(w@e[c])*1e6))
print('widths',tt.round(4).to_string())
print('cutoff',z[z.low>0].yld.max(),z[z.high>0].yld.min())
print('total ha, maize share of area and grain calories',z.a.sum(),a.MAIZ_A.sum()/a.sum().sum(),e.MAIZ_A.sum()/e.sum().sum())
print('MP low grain area share',D.at['Mpumalanga','low_grain_ha']/D.low_grain_ha.sum())
print('Mpumalanga, Northern Cape',D.loc[['Mpumalanga','Northern Cape']].to_string())
print('total pct crop shift',sum(abs(T.loc['A'].t/T.loc['A'].t.sum()-cec.mean(axis=1)/cec.mean(axis=1).sum()))/2)
out.mkdir(exist_ok=True)
D.to_csv(out/'provinces.csv')
T.to_csv(out/'maize_by_system.csv')
tt.to_csv(out/'sensitivity.csv')
pd.DataFrame(rows).to_csv(out/'deciles.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
navy='#163b60';teal='#008176';orange='#b3431e'
fig,axs=plt.subplots(1,2,figsize=(11.9,5.3))
fig.subplots_adjust(left=.127,right=.976,bottom=.18,top=.78,wspace=.36)
fig.text(.02,.93,'South Africa  |  What drives the 103-fold difference?',fontsize=17,color=navy,weight='bold')
fig.text(.02,.86,'SPAM 2020 compared with provincial shares of commercial production, averaged across three seasons',fontsize=11,color=navy)
for ax in axs:
    for sp in ['left','right','top']:ax.spines[sp].set_visible(False)
    ax.grid(axis='x',alpha=.18)
    ax.tick_params(length=0,pad=6)
ax=axs[0]
idx=D.t.sort_values().index
for c,v,lab in [(navy,D.t,'SPAM'),(orange,D.maize_official_mean_t,'Crop Estimates Committee')]:
    ax.scatter(100*v[idx]/v.sum(),np.arange(9),s=48,label=lab,color=c,zorder=3)
for j,i in enumerate(idx):
    ax.plot([100*D.t[i]/D.t.sum(),100*D.maize_official_mean_t[i]/D.maize_official_mean_t.sum()],[j,j],c='#acbac4',lw=2)
ax.set(yticks=np.arange(9),yticklabels=idx,xlim=(-1.5,62),xlabel='Share of national maize production (%)')
ax.legend(loc='lower right',frameon=False,fontsize=9)
ax.set_title('A    Provincial allocation of maize',loc='left',color=navy,weight='bold')
ax=axs[1]
for c,v,l in [(navy,e,'Original SPAM'),(orange,adjusted,'Maize reweighted'),(teal,both,'Maize and wheat reweighted')]:
    q=np.linspace(.05,.30,101)
    vals=[ends(a,v,f)[1] for f in q]
    ax.plot(100*q,vals,color=c,lw=2.5,label=l)
    ax.scatter(10,vals[20],s=38,c=c,zorder=4)
ax.axvline(10,color='#8c989e',ls=':',zorder=0)
ax.set(ylim=(0,145),xlabel='Share of grain harvested area (%)',ylabel='Upper / lower production')
ax.set_title('B    Sensitivity of the grain ratio',loc='left',color=navy,weight='bold')
ax.legend(frameon=False,fontsize=9,loc='upper right')
fig.text(.02,.031,'Each test preserves SPAM harvested areas and national production by crop. Reweighting is a diagnostic only.',fontsize=10,color=navy)
fig.savefig(out/'diagnostic.png',dpi=180)
