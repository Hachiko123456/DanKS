"""Independent audit of reported S-Pre1 contributions. Read archived results only."""
from pathlib import Path
import csv,json,collections,math
import numpy as np
O=Path(__file__).resolve().parent
D=O.parent/'guance_v51_middle_independent_20261214/solo_pretrain_audit'
with (D/'out_spre1/rotations.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
assert len(rows)==6402
m={(int(r['deal_idx']),r['shift'],r['partner']):r for r in rows}
pairs=sorted(set((d,s) for d,s,p in m))
assert len(pairs)==3201
cats=['FOL_opp_a100_bomb','FOL_opp_both_play_diff']
def get(d,s,p):return m[d,s,p]
def data(r):
 g=int(r['delta_g']); assert int(r['g_v51'])-int(r['g_a100'])==g
 early=int(r['div_my_rem'])>=18;kind=r['div_cat'];two=kind in cats
 return np.array([g,g*(kind==cats[0]),g*(kind==cats[1]),g*two,g*early,g*early*two,int(early),int(two),int(kind.startswith('FOL_partner'))*g],float)
def analyze(use):
 pp=[(d,s) for d,s in pairs if use(get(d,s,'v46'))]
 z=np.stack([data(get(d,s,'v46'))-data(get(d,s,'hco_avg')) for d,s in pp])
 ids,ind=np.unique([d for d,s in pp],return_inverse=True)
 n=len(ids);k=len(pp)
 sums=np.zeros((n,z.shape[1]));np.add.at(sums,ind,z)
 means=z.mean(axis=0);se=((sums-np.bincount(ind)[:,None]*means)**2).sum(axis=0)**.5/k*(n/(n-1))**.5
 print(k,n,'mean lower upper')
 print(np.round(np.stack([means,means-1.96*se,means+1.96*se]).T,5))
 print('shares',np.round(means[1:6]/means[0],5))
 rng=np.random.default_rng(610)
 estimate=[]
 for _ in range(100):
  ss=sums[rng.integers(0,n,(100,n))].sum(axis=1)
  estimate.extend((ss[ss[:,0]!=0,3]/ss[ss[:,0]!=0,0]).tolist())
 print('ratio diagnostic only, unstable small denominator',np.percentile(estimate,[2.5,50,97.5]))
analyze(lambda r:True);analyze(lambda r:r['cell_id']=='S5')
for p in ('hco_avg','v46'):
 z=[r for r in rows if r['partner']==p]
 print(p,len(z),sum(int(r['div_my_rem'])>=18 for r in z),sum(int(r['diverged']) for r in z),sum(r['div_cat'] in cats for r in z))
 for k in cats:
  zz=[r for r in z if r['div_cat']==k]
  print(k,len(zz),np.mean([int(r['delta_g']) for r in zz]),collections.Counter(r['div_v51_kind'] for r in zz))
print('same cat',sum(get(d,s,'v46')['div_cat']==get(d,s,'hco_avg')['div_cat'] for d,s in pairs))
a=json.loads((D/'out_spre2/summary.json').read_bytes())
for k in ('pAvg_oAvg','pAvg_oV46','pV46_oV46'):
 for name in ['v51','a100','v46']:
  x=a['part_2a_headroom'][k][name];print(k,name,*[x['econ'][v]['ci95'] for v in ['middle_sym_2x','middle_2x4x_cap17_5']])
for t,r in a['part_2b_temp_calibration']['by_temperature'].items():
 print(t,r['l1_dist_vs_human_3seats'],r['a100_solo_with_hco_avg_T_vs_v46']['ev'])

