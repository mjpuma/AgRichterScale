import pandas as pd,numpy as np,rasterio as rio
from pathlib import Path
root=Path.home()/'GitHub'
k=pd.read_csv(Path('build')/'results/kcal_factor_check.csv',index_col=0).kcal_per_g.iloc[:8]
countries=pd.read_csv(Path('build')/'results/country_envelope_metrics.csv',index_col=0).width_10pct
def metric(h,p):
 h=h.sum(1);p=p@k.values
 m=(h>0)&(p>0);h=h[m];p=p[m]
 i=np.argsort(p/h)
 x=np.r_[0,h[i].cumsum()/h.sum()];v=np.r_[0,p[i].cumsum()/p.sum()]
 return (1-np.interp(.9,x,v))/np.interp(.1,x,v),1-2*np.sum(np.diff(x)*(v[1:]+v[:-1])/2)
exec(Path('uniform.py').read_text().split('def metric')[0])
t=pd.read_csv('groups.csv')
rows=[]
for n in ['Saudi Arabia','Serbia','Zimbabwe']:
 g=d[d.ADM0_NAME==n]
 h,p,y=[g[[l+c for c in k.index]].values for l in 'HPY']
 w=metric(h,p)[0]
 for j,c in enumerate(k.index):
  u=t[(t.country==n)&(t.crop==c)&t.uniform]
  if u.empty:continue
  for name in ['all',*u.province]:
   m=g.ADM1_NAME.isin(u.province if name=='all' else [name]).values
   q=p.copy()
   q[m,j]=h[m,j]*p[:,j].sum()/h[:,j].sum()
   if p[~m,j].sum()>0:q[~m,j]*=(p[:,j].sum()-q[m,j].sum())/p[~m,j].sum()
   assert np.allclose(q.sum(0),p.sum(0))
   rows.append([n,c,name,100*h[m,j].sum()/h.sum(),w,metric(h,q)[0]])
 for c in ['WHEA_A','BARL_A']:
  if n!='Serbia':continue
  j=list(k.index).index(c);a=list(k.index).index('MAIZ_A')
  q=p.copy()
  for region in g.ADM1_NAME.unique():
   m=g.ADM1_NAME.values==region
   z=y[m,j].copy();z[z<=0]=np.average(z,weights=h[m,j])
   q[m,a]=z*h[m,a]*p[m,a].sum()/(z@h[m,a])
  rows.append([n,'MAIZ_A','proxy '+c,100*h[:,a].sum()/h.sum(),w,metric(h,q)[0]])
r=pd.DataFrame(rows,columns='country crop region area_pct W10 test'.split())
r.to_csv('drivers.csv',index=False)
print(r[(r.region=='all')|r.region.str.startswith('proxy')|((r.test-r.W10).abs()>.1)].round(3).to_string(index=False))
import rasterio as rio
z=d[d.ADM0_NAME.isin(['Saudi Arabia','Serbia','South Africa'])]
out=[]
for file in ['irrigated','rainfed']:
 with rio.open(file+'.tif') as f:
  for i,c in enumerate(f.descriptions[:8],1):
   key=c.upper()+'_A'
   a=np.nan_to_num(f.read(i).ravel()[z.index].astype(float).clip(min=0))
   for (n,r),idx in z.groupby(['ADM0_NAME','ADM1_NAME']).indices.items():
    out.append([n,r,key,file,a[idx].sum()])
v=pd.DataFrame(out,columns=['country','province','crop','system','ha']).pivot(index=['country','province','crop'],columns='system',values='ha').reset_index().merge(t)
v['irr_pct']=100*v.irrigated/(v.irrigated+v.rainfed)
v.to_csv('water.csv',index=False)
print(v[(v.country!='South Africa')&v.crop.isin(['WHEA_A','MAIZ_A'])].groupby(['country','crop','uniform']).irr_pct.agg(['min','max','mean']).round(2))
print(v[(v.country=='Saudi Arabia')&v.crop.isin(['WHEA_A','MAIZ_A'])&v.uniform][['province','crop','irr_pct']].round(2))
with rio.open('yield-rainfed.tif') as f, rio.open('rainfed.tif') as hfile:
 for i in [1,3]:
  a=f.read(i).ravel()[z.index]
  m=hfile.read(i).ravel()[z.index]>0
  print(f.descriptions[i-1],z[m].assign(value=a[m]).groupby('ADM0_NAME').value.agg(['size','nunique','min','max']))
