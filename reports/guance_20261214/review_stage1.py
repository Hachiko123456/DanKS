"""Independent arithmetic checks on archived Stage 1 only."""
from pathlib import Path
import json,csv
import numpy as np
O=Path(__file__).resolve().parent
D=O.parent/'guance_v51_middle_independent_20261214/stage1_zero_train_verify'
e1,e2,e3,e4=[json.loads((D/f'out_exp{i}/summary.json').read_bytes()) for i in range(1,5)]
with (D/'out_exp2/rotations_2x2.csv').open(encoding='utf-8-sig') as f:
 rows=list(csv.DictReader(f))
indexed={(int(r['deal_idx']),r['shift'],r['partner']):r for r in rows}
keys=sorted({(d,s) for d,s,p in indexed})
assert len(indexed)==len(rows)==6402 and len(keys)==3201
def effects(r):
 aa,va,av,vv=[int(r['g_'+x]) for x in ('AA','VA','AV','VV')]
 assert set([aa,va,av,vv])<={-4,-2,-1,1,2,4}
 cur=(va-aa+vv-av)/2;future=(av-aa+vv-va)/2
 vector=[vv-aa,va-aa,vv-av,cur,future,(vv-va)-(av-aa)]
 assert all(v==float(r[k]) for v,k in zip(vector,['dg_full','dg_1step_AtoV','dg_1step_VtoA','dg_1step_shap','dg_cont_shap','dg_interact']))
 return vector
R=[]
def summarize(label,keylist,select=lambda r:True):
 ids,ind=np.unique([i for i,_ in keylist],return_inverse=True)
 n=len(ids);size=len(keylist)
 partner={}
 for p in ('hco_avg','v46'):
  entries=[indexed[d,s,p] for d,s in keylist]
  partner[p]=np.array([effects(r) for r in entries])*np.array([int(select(r)) for r in entries])[:,None]
 partner['DiD']=partner['v46']-partner['hco_avg']
 for p,x in partner.items():
  sums=np.zeros((n,6));np.add.at(sums,ind,x)
  mean=x.mean(0);h=1.96*np.sqrt(n/(n-1)*((sums-np.bincount(ind)[:,None]*mean)**2).sum(0))/size
  for k,l,v,u in zip(['total','first_then_A','first_then_V','first','continuation','interaction'],mean-h,mean,mean+h):
   R.append(dict(subset=label,partner=p,rotations=size,deals=n,metric=k,mean=v,lo=l,hi=u))
  print(label,p,size,n,'total/first/continuation',np.round(np.column_stack([mean,mean-h,mean+h])[[0,3,4]].ravel(),4))
  if p=='DiD':
   rng=np.random.default_rng(20261214)
   # Resample deals. A ratio of signed contributions need not lie between 0 and 1.
   ratios=[]
   for _ in range(100):
    a=sums[rng.integers(n,size=(100,n))].sum(axis=1)
    ratios.extend(a[a[:,0]!=0,3]/a[a[:,0]!=0,0])
   print('share',mean[3]/mean[0],np.percentile(ratios,[2.5,97.5]))
summarize('P_MID',keys)
summarize('S5',[k for k in keys if indexed[*k,'v46']['cell_id']=='S5'])
def bomb(r):return r['div_cat']=='FOL_opp_a100_bomb'
summarize('a100_bomb_contribution',keys,bomb)
both=[k for k in keys if all(bomb(indexed[*k,p]) for p in ['hco_avg','v46'])]
print('both classified',len(both))
if both:summarize('both_a100_bomb',both)
for p in ['hco_avg','v46']:
 z=[r for r in rows if r['partner']==p and bomb(r)]
 print('conditional first',p,len(z),np.mean([effects(r)[3] for r in z]))
with (O/'stage1_effects.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=R[0].keys());w.writeheader();w.writerows(R)
for env in ['v51_solo_avg','v51_solo_v46']:
 for name,a in e4[env]['arms'].items():
  assert abs((a['dl_newly_caused_cnt']-a['dl_saved_cnt'])/e4[env]['n_games']*100-a['delta_dl_pct']['mean'])<1e-5
print('10 arm double-loss aggregate checks OK')
for k,v in e3['regimes'].items():
 print(k,[(x['n_train_steps'],x['oos_mse_Q'],x['oos_explained_var']) for x in v['layer_3b_offline_critic'].values()])

