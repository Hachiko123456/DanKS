"""Recompute paired outcomes, transitions and risk. Read only archived files, no inference."""
import csv,hashlib,json,collections,math
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
D=O.parent/'guance_v51_middle_independent_20261214/exp_bomb_620m/out_formal_620000000_2000'
meta=json.loads((D/'manifest.json').read_text(encoding='utf-8-sig'))
assert hashlib.sha256((D.parent/'run_bomb_policy_620m.py').read_bytes()).hexdigest()==meta['sha256']['run_bomb_policy_620m_py']
arms=meta['arms']
envs=meta['envs']
keys=['G','win','DW','DL','net','capped','loss8','hiDL','sym','trigger','loss12','high','boom','urgent_opp','urgent_play']
vals={e:np.full((5,2000,2 if e=='dual_v46' else 4,len(keys)),np.nan) for e in envs}
with (D/'games.csv').open(encoding='utf-8-sig') as f:
 for r in csv.DictReader(f):
  e=r['env'];a=arms.index(r['arm']);d=int(r['deal_idx']);sh=int(r['shift'])
  assert int(r['seed'])==620000000+d and np.isnan(vals[e][a,d,sh,0])
  order=list(map(int,r['finish_order'].split('-')))
  assert sorted(order)==list(range(4))
  g=(1 if order[0]%2==0 else -1)*[0,4,2,1][order.index(order[0]^2)]
  assert g==int(r['g']) and (g>0)==int(r['won']) and (g==-4)==int(r['dl'])
  opp=[float(r[k]) for k in ('left_os','right_os')]
  m=sum(4 if t>=7.3 else 2 if t>=5.5 else 1 for t in opp)/2
  ms=sum(2 if t>=7.3 else 1 for t in opp)/2
  ss=[2 if float(r[k])>=7.3 else 1 for k in (('self_os','partner_os') if e=='dual_v46' else ('self_os',))]
  s=sum(ss)/len(ss)
  net=s*m*g-.15;cap=sum(max(-17.5,min(17.5,t*m*g)) for t in ss)/len(ss)-.15
  sym=s*ms*g-.15
  for k,v in [('net_uncapped',net),('net_capped',cap),('net_sym2x',sym)]:assert abs(v-float(r[k]))<1e-5,(k,v,r)
  vals[e][a,d,sh]=[g,g>0,g==4,g==-4,net,cap,net<=-8,g==-4 and s*m>=2,sym,int(r['overrides_cnt'])>0,net<=-12,s*m>=2,int(r['bombs_played_cnt']),int(r['urg_le5_bomb_opp']),int(r['urg_le5_bomb_play'])]
assert sum(x.size//len(keys) for x in vals.values())==100000
for e,x in vals.items():
 assert np.isfinite(x).all()
 for a in range(1,5):
  no=x[a,:,:,9]==0
  assert np.array_equal(x[a][no],x[0][no])
vals['solo_pool']=np.concatenate([vals['solo_avg'],vals['solo_v46']],axis=2)
def ci(y):
 by=y.mean(axis=1);mu=by.mean();h=1.96*by.std(ddof=1)/math.sqrt(len(by))
 return [round(t,7) for t in (mu,mu-h,mu+h)]
stats=[];flows=[]
for e,x in vals.items():
 b=x[0];n=b[:,:,0].size
 print(e,n,'base',np.round(b.mean(axis=(0,1))[:9],5))
 for a in range(1,5):
  y=x[a];v=y-b
  for j,k in enumerate(keys):
   mean,lo,hi=ci(v[:,:,j]);stats.append(dict(env=e,arm=arms[a],metric=k,deals=2000,rows=n,baseline=b[:,:,j].mean(),changed=y[:,:,j].mean(),delta=mean,low=lo,high=hi))
  if a==1 or e=='solo_pool':
   print(arms[a],int(y[:,:,9].sum()),'G WR DW DL net cNet loss8 loss12',*[ci(v[:,:,j]) for j in (0,1,2,3,4,5,6,10)])
   print('tail5',*[np.sort(t[:,:,4].ravel())[:n//20].mean() for t in [b,y]],'sd',*[t[:,:,4].std() for t in [b,y]])
  z=collections.Counter((int(i),int(j)) for i,j in zip(b[:,:,0].flat,y[:,:,0].flat))
  if e=='solo_pool' and a==1:
   for i in [-4,-2,-1,1,2,4]:
    print(i,[z[i,j] for j in [-4,-2,-1,1,2,4]],'change',int((y[:,:,0]==i).sum()-(b[:,:,0]==i).sum()))
   print('winner flips',int(((b[:,:,0]<0)&(y[:,:,0]>0)).sum()),int(((b[:,:,0]>0)&(y[:,:,0]<0)).sum()))
  for (i,j),ct in sorted(z.items()):flows.append(dict(env=e,arm=arms[a],before=i,after=j,count=ct,delta_G=(j-i)*ct))
for name,records in [('metrics620',stats),('transitions620',flows)]:
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)

# Equal-weighted solo mixture. Paired deal bootstrap of the bottom 5% mean.
x=vals['solo_pool']; b,y=x[:2,:,:,4]
amounts=np.unique(x[:2,:,:,4])
def counts(w):
 return np.stack([(w==a).sum(axis=1) for a in amounts],axis=1)
def tail(c):
 cut=800
 mass=np.minimum(c,np.maximum(0,cut-np.cumsum(c,axis=-1)+c))
 return (mass*amounts).sum(axis=-1)/cut
cb,cy=counts(b),counts(y)
rng=np.random.default_rng(620000000)
d=[]
for _ in range(100):
 ix=rng.integers(0,2000,(100,2000))
 d.extend(tail(cy[ix].sum(1))-tail(cb[ix].sum(1)))
print('bottom 5% in beans',tail(cb.sum(0))*4000,tail(cy.sum(0))*4000,np.percentile(d,[2.5,97.5])*4000)
for a in (0,1,2,3,4):
 print(arms[a], 'mean beans',x[a,:,:,4].mean()*4000,'cap',x[a,:,:,5].mean()*4000,'loss8/12, high dl, high n',x[a,:,:,[6,10,7,11]].sum(axis=(1,2)))
for kind,mask in [('G worse',x[1,:,:,0]<x[0,:,:,0]),('G better',x[1,:,:,0]>x[0,:,:,0])]:
 print(kind,mask.sum(),(y-b)[mask].sum()*4000/16000)
print('guard effect: C_nocap - C_union',ci(x[4,:,:,0]-x[3,:,:,0]),ci(x[4,:,:,4]-x[3,:,:,4]))
print('A vs base G and net',ci(x[1,:,:,0]-x[0,:,:,0]),ci((y-b)*4000))

