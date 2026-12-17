import pandas as pd,numpy as np,rasterio as rio
from pathlib import Path
root=Path.home()/'GitHub'
k=pd.read_csv(Path('build')/'results/kcal_factor_check.csv',index_col=0).kcal_per_g.iloc[:8]
countries=pd.read_csv(Path('build')/'results/country_envelope_metrics.csv',index_col=0).width_10pct
assert len(countries)==136
src=Path('geo.csv')
d=pd.read_csv(src,usecols=['grid_code','x','y','ADM0_NAME','ADM1_NAME','FIPS1'],keep_default_na=False).set_index('grid_code',verify_integrity=True)
assert np.all((90-d.y).mul(12).apply(np.floor)*4320+np.floor((180+d.x)*12)==d.index)
print(len(d),d.FIPS1.nunique(),d.groupby(['ADM0_NAME','ADM1_NAME']).FIPS1.nunique().max())
for l,file in zip('HPY',['harvested_area','production','yield']):
 total=np.zeros(2160*4320)
 with rio.open(file+'.tif') as f:
  for i,c in enumerate(f.descriptions[:8],1):
   a=np.nan_to_num(f.read(i).ravel().astype(float).clip(min=0))
   d[l+c.upper()+'_A']=a[d.index]
   total+=a
 if l=='H':
  print(total.sum(),total[d.index].sum())
d=d[d.ADM0_NAME.isin(countries.index)]
print(d.ADM1_NAME.value_counts().head(),(d.ADM1_NAME=='').sum())
def metric(h,p):
 h=h.sum(1);p=p@k.values
 m=(h>0)&(p>0);h=h[m];p=p[m]
 i=np.argsort(p/h)
 x=np.r_[0,h[i].cumsum()/h.sum()];v=np.r_[0,p[i].cumsum()/p.sum()]
 return (1-np.interp(.9,x,v))/np.interp(.1,x,v),1-2*np.sum(np.diff(x)*(v[1:]+v[:-1])/2)
results=[];tables=[]
for n in countries.index:
 g=d[d.ADM0_NAME==n]
 h,p,y=[g[[l+c for c in k.index]].values for l in 'HPY']
 a,b=np.where(h>0)
 t=pd.DataFrame(dict(province=g.ADM1_NAME.values[a],crop=k.index.values[b],ha=h[a,b],tonnes=p[a,b],Y=y[a,b]))
 u=t.groupby(['province','crop']).agg(cells=('ha','size'),ha=('ha','sum'),tonnes=('tonnes','sum'),minimum=('Y','min'),maximum=('Y','max'))
 u['country']=n
 u['uniform']=(u.cells>=2)&(u.minimum==u.maximum)
 u['large']=u.uniform&(u.cells>=10)&(u.ha>=10000)
 u['low']=u.large&(u.minimum<100)
 u['all_low']=u.uniform&(u.minimum<100); u['wide']=u.uniform&(u.ha>=10000)
 u['extreme']=u.low|(u.large&(u.minimum>15000))
 u['area_pct']=100*u.ha/h.sum()
 tables.append(u.reset_index())
 w,gin=metric(h,p)
 row=dict(country=n,paper=countries[n],W10=w,gini=gin,ha=h.sum())
 for label in ['all_low','wide','low','extreme','large','uniform']:
  r=u[u[label]]
  q=p.copy();remove=np.zeros_like(h,dtype=bool)
  for j,c in enumerate(k.index):
   names=r.index.get_level_values(0)[r.index.get_level_values(1)==c]
   if not len(names):continue
   m=g.ADM1_NAME.isin(names).values
   remove[:,j]=m
   q[m,j]=h[m,j]*p[:,j].sum()/h[:,j].sum()
   if p[~m,j].sum()>0:q[~m,j]*=(p[:,j].sum()-q[m,j].sum())/p[~m,j].sum()
   else:q[:,j]=h[:,j]*p[:,j].sum()/h[:,j].sum()
  assert np.allclose(q.sum(0),p.sum(0))
  v,gi=metric(h,q)
  row.update({label:len(r),label+'_pct':r.area_pct.sum(),label+'_W10':v,label+'_change':100*(v/w-1),label+'_gini':gi,label+'_drop':metric(np.where(remove,0,h),np.where(remove,0,p))[0] if h[~remove].sum()>0 and p[~remove].sum()>0 else np.nan})
 results.append(row)
s=pd.DataFrame(results);t=pd.concat(tables,ignore_index=True)
s.to_csv('countries.csv',index=False)
t.to_csv('groups.csv',index=False)
t[t.uniform].sort_values('ha',ascending=False).to_csv('uniform.csv',index=False)
