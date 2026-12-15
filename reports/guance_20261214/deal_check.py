"""Pre-deal diagnostics only. Never feed reconstructed hands back to a policy."""
from pathlib import Path
import sys,json,csv,random,statistics,collections
import numpy as np
O=Path(__file__).resolve().parent
L=Path('D:/project/guance/local_data')
sys.path.insert(0,str(L.parent/'src'))
from guance.domain.cards import full_deck,card_parts
from guance.domain.opening_strength import extract_opening_hand_features as score
deck=list(full_deck())
assert len(set(deck))==108
def read(name):
 with (O/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def profile(h,v):
 z=score(h,v)
 return [round(100*z.score),int(z.score<3),int(z.score>=7.3),z.n_wild,sum((c&15)==15 for c in h),sum((c&15)==14 for c in h),z.no_top_control]
def deals(r,check=True):
 p=json.loads((L/'replays'/r['replay_rel_path']).read_bytes())
 m=p['my_seat'];v=int(p['level']);h=p['my_initial_hand'];mate=[c for a in p['actions'] if a['player']==(m+2)%4 for c in a['cards']]
 opp=[c for a in p['actions'] if (a['player']-m)%2 for c in a['cards']]
 missing=set(deck)-set(h+mate+opp)
 assert len(h)+len(mate)+len(opp)+len(missing)==108
 if len(mate)<27:
  assert len(opp)==54
  mate+=sorted(missing)
 assert len(mate)==len(set(mate))==27
 f=profile(h,v);g=profile(mate,v)
 if check and r['opening_strength']:assert abs(f[0]-float(r['opening_strength'])*100)<.01
 return f,g
rows=read('ledger')
keys=['score','weak','strong','wild','big','small','none']
d=[]
for r in rows:
 f,g=deals(r)
 d.append(dict(game_id=r['game_id'],id=r['id'],**{k:(x/100 if k=='score' else x) for k,x in zip(keys,f)},**{'mate_'+k:(x/100 if k=='score' else x) for k,x in zip(keys,g)},team=(f[0]+g[0])/100,opp_jokers=4-sum(f[4:6]+g[4:6]),opp_wild=2-f[3]-g[3],M=r['M'],G=r['G'],my_rank=r['my_rank'],partner_rank=r['partner_rank'],net=r['net_bean_delta']))
with (O/'deal_check.csv').open('w',encoding='utf-8-sig',newline='') as w:
 writer=csv.DictWriter(w,fieldnames=d[0]);writer.writeheader();writer.writerows(d)
for name,z in [('total',d),('won',[x for x in d if int(x['G'])>0]),('lost',[x for x in d if int(x['G'])<0]),('dl',[x for x in d if int(x['G'])==-4]),('M>=2',[x for x in d if float(x['M'])>=2]),('M<2',[x for x in d if float(x['M'])<2]),('last7',d[-7:])]:
 print(name,len(z),[round(statistics.mean(x[k] for x in z),3) for k in ['score','mate_score','team']],sum(x['opp_jokers'] for x in z),sum(x['opp_wild'] for x in z),flush=True)
def simulate(n,seed):
 rng=random.Random(seed)
 vlist=[int(r['level']) for r in rows]
 out=np.empty((n,len(rows),2,len(keys)),dtype=np.int32)
 for i in range(n):
  for j,v in enumerate(vlist):
   a=rng.sample(deck,54)
   out[i,j,0]=profile(a[:27],v);out[i,j,1]=profile(a[27:],v)
 return out
actual=np.array([deals(r) for r in rows])[None,:,:,:]
def totals(a):
 s=a.sum(axis=1)
 return {**{label+'_'+k:s[:,col,j]/(2100 if j==0 else 1) for col,label in enumerate(['me','mate']) for j,k in enumerate(keys)},
 'team_mean':s[:,:,0].sum(axis=1)/2100,'top_cards':s[:,:,3:6].sum(axis=(1,2)),
 'both_weak':(a[:,:,:,1].sum(axis=2)==2).sum(axis=1),
 'last7':a[:,-7:,:,0].sum(axis=(1,2))/700}
if __name__=='__main__':
 n=10000
 obs=totals(actual); sims=totals(simulate(n,20261214))
 with (O/'fair_reference.csv').open('w',newline='',encoding='utf-8-sig') as w:
  writer=csv.writer(w);writer.writerow(['metric','observed','random_mean','q025','q975','P_le','P_ge','replicates'])
  for k,x in sims.items():
   z=obs[k][0]; s=[z,x.mean(),*np.percentile(x,[2.5,97.5]),(x<=z).mean(),(x>=z).mean()]
   print(k,*np.round(s,4));writer.writerow([k,*s,n])
 
