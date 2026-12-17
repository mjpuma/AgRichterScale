import pandas as pd,numpy as np,rasterio as rio
from pathlib import Path
k=pd.read_csv(Path.home()/'GitHub/AgRichterScale/results/kcal_factor_check.csv',index_col=0).kcal_per_g.iloc[:8]
def calc(h,p):
 m=(h>0)&(p>0)
 h,p=np.asarray(h[m]),np.asarray(p[m])
 i=np.argsort(p/h)
 x=np.r_[0,h[i].cumsum()]; v=np.r_[0,p[i].cumsum()]
 x/=x[-1]
 s=2912424843201581
 return [x.size-1,v[-1],100*(1-np.interp(v[-1]-s,v,x)),100*np.interp(s,v,x),(v[-1]-np.interp(.9,x,v))/np.interp(.1,x,v)]
out=[];rows=[]
base=Path.home()/'GitHub/AgriRichterScale'
frames=[]
for l in 'HP':
 [path]=base.glob('spam2020*/*/*_'+l+'_TA.csv')
 a=pd.read_csv(path,usecols=['grid_code','ADM0_NAME','ADM1_NAME','x','y',*k.index]).set_index('grid_code',verify_integrity=True)
 frames.append(a)
a,b=frames
old=b.drop(columns=k.index).join(a[k.index].add_prefix('H'),how='inner').join(b[k.index].add_prefix('P')).fillna(0)
new=old[old.ADM0_NAME=='South Africa'].copy()
assert np.all(np.floor((90-new.y)*12)*4320+np.floor((180+new.x)*12)==new.index)
for l,file in zip('HPY',['harvested_area','production','yield']):
 with rio.open(file+'.tif') as f:
  for i,c in enumerate(f.descriptions[:8],1):
   new[l+c.upper()+'_A']=np.nan_to_num(np.maximum(0,f.read(i).ravel()[new.index].astype(float)))
for label,d in [("r0",old),("r2",new)]:
 if label=='r0':out.append(['global r0']+calc(sum(d['H'+c] for c in k.index),sum(d['P'+c]*f*1e6 for c,f in k.items())))
 z=d[d.ADM0_NAME=='South Africa']
 out.append(["South Africa "+label]+calc(sum(z["H"+c] for c in k.index),sum(z["P"+c]*f*1e6 for c,f in k.items()))[:2]+[None,None]+[calc(sum(z["H"+c] for c in k.index),sum(z["P"+c]*f*1e6 for c,f in k.items()))[-1]])
 for name,g in z.groupby('ADM1_NAME'):
  for c in ['MAIZ_A','WHEA_A']:
   a=g['H'+c];b=g['P'+c];y=g.loc[a>0,'Y'+c] if label=='r2' else pd.Series(dtype=float)
   rows.append([label,name,c,a.sum(),b.sum(),1000*b.sum()/a.sum() if a.sum() else None,(a>0).sum(),y.min(),y.max()])
 if label=='r2':
  for c in k.index:
   g=z[z['H'+c]>0];print(c,g['Y'+c].value_counts().head(1).to_dict())
h=np.zeros((2160,4320));p=h.copy()
for file,arr in [('production',p),('harvested_area',h)]:
 with rio.open(file+'.tif') as f:
  for i,c in enumerate(f.descriptions[:8],1):
   arr+=np.nan_to_num(np.maximum(f.read(i).astype(float),0))*(k[c.upper()+'_A']*1e6 if file=='production' else 1)
out.append(['global r2']+calc(h,p))
pd.DataFrame(out,columns='release cells kcal upper_pct lower_pct W10'.split()).to_csv('comparison.csv',index=False)
pd.DataFrame(rows,columns='release province crop ha tonnes kg_ha cells min_published_kg_ha max_published_kg_ha'.split()).to_csv('province.csv',index=False)
