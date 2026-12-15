"""Audit published diagnostics, no policy calls. Population reweighting is a sensitivity check."""
import collections,csv,hashlib,math,json
from pathlib import Path
O=Path(__file__).resolve().parent
D=O.parent/'guance_v51_middle_independent_20261214/diag_610m/out_formal_610000000_2000'
def read(name):
 with (D/name).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
m=json.loads((D/'manifest.json').read_bytes())
assert hashlib.sha256((D.parent/'run_diag_610m.py').read_bytes()).hexdigest()==m['sha256']['run_diag_610m_py']
C=collections.Counter
def ci(rows,val,weight=lambda x:1):
 ws=C();vs=C()
 for r in rows:
  k=r['deal_idx'];w=weight(r);ws[k]+=w;vs[k]+=w*val(r)
 n=len(ws);den=sum(ws.values());v=sum(vs.values())/den
 se=math.sqrt(n/(n-1)*sum((vs[k]-v*ws[k])**2 for k in ws))/den
 return [round(j,5) for j in (v,v-1.96*se,v+1.96*se)]
def key(r):return r['deal_idx'],r['shift'],r['partner'],r['hero']
games={}
for r in read('games.csv'):
 k=key(r);assert k not in games and int(r['seed'])==610000000+int(k[0])
 order=list(map(int,r['finish_order'].split('-')));assert sorted(order)==[0,1,2,3]
 g=(1 if order[0]%2==0 else -1)*[0,4,2,1][order.index(order[0]^2)]
 gross=float(r['s_mult'])*float(r['m_mult'])*g
 assert g==int(r['g']) and abs(gross-.15-float(r['net_uncapped']))<1e-6
 assert abs(max(-17.5,min(17.5,gross))-.15-float(r['net_capped']))<1e-6
 games[k]=r
assert len(games)==32000
def diff(r,p,k):
 a,b=(games[r['deal_idx'],r['shift'],p,h] for h in ['v51','a100'])
 assert a['cell_id']==b['cell_id']==r['cell_id']
 return float(a[k])-float(b[k])
base=[r for r in games.values() if r['partner']=='hco_avg' and r['hero']=='v51']
for k in ['all','weak','mid','S5','S4','S7']:
 z=[r for r in base if k in ('all',r['partner_tier'],r['cell_id'])]
 print(k,len(z),len(set(r['deal_idx'] for r in z)),'interaction',ci(z,lambda r:diff(r,'v46','g')-diff(r,'hco_avg','g')))
 for p in ['hco_avg','v46']:
  print(p,'G',ci(z,lambda r:diff(r,p,'g')),'dl',ci(z,lambda r:diff(r,p,'dl')),'net',ci(z,lambda r:diff(r,p,'net_uncapped')),'absolute net',*[ci(z,lambda r:float(games[r['deal_idx'],r['shift'],p,h]['net_uncapped'])) for h in ['v51','a100']])
cf=list(read('cf_bidirectional.csv'))
assert len(cf)==len(set(r['state_uid'] for r in cf))==1000
assert sum(int(r['n_cands'])*9 for r in cf)==21474
def stratum(r):return (r['partner'],r['partner_tier'],r['phase'],r['direction'])
def statekey(r):return key(r)+(r['state_uid'].split('_s')[-1],)
need={statekey(r):r for r in cf}
n=C();freq=C();cnt=C();audit=C();strata=C(stratum(r) for r in cf)
for r in read('bomb_states.csv'):
 k=key(r);cnt[k]+=1;assert r['feat_parity_ok']=='1'
 r['direction']='over_bomb' if r['top1_is_bomb']=='1' else 'under_bomb'
 h=r['hero'];n[h]+=1
 audit[h,'filtered']+=int(r['m4_pass_top1_lt_097']=='0')
 if r['direction']=='under_bomb':
  audit[h,'under']+=1;audit[h,'miss']+=int(r['m4_has_any_bomb']=='0')
 if h=='v51' and (r['direction']=='under_bomb' or int(r['n_nonbomb'])>0 or int(r['pass_rank'])>0):
  freq[stratum(r)]+=1
 ident=k+(r['step_count'],)
 if ident in need:
  a=need.pop(ident)
  assert stratum(r)==stratum(a) and a['top1_kind']==r['top1_kind']
  a['meta']=r
assert not need and all(cnt[k]==int(r['hero_bomb_legal_turns']) for k,r in games.items())
print('bomb',n,audit,'population',len(freq),'strata',len(strata))
assert set(freq)==set(strata)
for r in cf:
 assert not set(r['sel_seeds'].split(';'))&set(r['eval_seeds'].split(';'))
 assert len(set((r['sel_seeds']+';'+r['eval_seeds']).split(';')))==8
 for t in ['sel','eval','true']:
  assert float(r[t+'_g_best_alt'])-float(r[t+'_g_top1'])==float(r[t+'_delta_g'])
 r['w']=freq[stratum(r)]/strata[stratum(r)]
 r['trig']=float(r['sel_delta_g'])>.30
 r['drift']=float(r['true_g_top1'])!=float(games[key(r)]['g'])
 r['gap']=float(r['eval_g_top1'])-float(r['true_g_top1'])
 r['dg_gap']=float(r['eval_delta_g'])-float(r['true_delta_g'])
 r['true_dl']=int(float(r['true_g_best_alt'])==-4)-int(float(r['true_g_top1'])==-4)
print('cf deals',len({r['deal_idx'] for r in cf}),'orig replay mismatches',sum(r['drift'] for r in cf),'g0 gap',ci(cf,lambda r:r['gap']),'dg_gap',ci(cf,lambda r:r['dg_gap']))
out=[]
for dr in ['over_bomb','under_bomb']:
 pool=[r for r in cf if r['direction']==dr]
 for group,fn in [('all',lambda r:True),('filtered',lambda r:r['m4_pass_top1_lt_097']=='0'),('kept',lambda r:r['m4_pass_top1_lt_097']=='1'),('early',lambda r:r['phase']=='early'),('mid',lambda r:r['phase']=='mid'),('5plus',lambda r:r['top1_bomb_tier']=='5plus'),('weak',lambda r:r['partner_tier']=='weak'),('miss',lambda r:r['m4_has_best_alt']=='0'),('original_ok',lambda r:not r['drift'])]:
  sample=[r for r in pool if fn(r)];z=[r for r in sample if r['trig']]
  if len(z)<2:continue
  for reweight in ([0,1] if group=='all' else [0]):
   w=lambda r:r['w'] if reweight else 1
   res=dict(direction=dr,subset=group,weighted=reweight,n=len(sample),triggered=len(z),deals=len({r['deal_idx'] for r in z}),mismatch=sum(r['drift'] for r in z))
   for v in ['eval_delta_g','true_delta_g','eval_delta_dl','true_dl','dg_gap']:
    res[v]=ci(z,lambda r:float(r[v]),w)
   res['all_eval']=ci(sample,lambda r:r['trig']*float(r['eval_delta_g']),w)
   res['all_true']=ci(sample,lambda r:r['trig']*float(r['true_delta_g']),w)
   out.append(res)
   print(dr,group,reweight,len(sample),len(z),res['eval_delta_g'],res['true_delta_g'],res['true_dl'],res['all_eval'])
with (O/'review_610_cf.csv').open('w',encoding='utf-8-sig',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)

def extra(r):
 g=games[key(r)]
 return float(g['s_mult'])*float(g['m_mult'])*float(r['true_delta_g'])
for dr in ('under_bomb','over_bomb'):
 z=[r for r in cf if r['direction']==dr and r['trig']]
 print(dr,'triggered',len(z),'true pressure net diff',ci(z,extra),'positive,negative,neutral',C((float(x['true_delta_g'])>0)-(float(x['true_delta_g'])<0) for x in z))
 print('net freq weighted',ci(z,extra,lambda r:r['w']))
 print('true control',ci(z,lambda r:r['true_dl']))
for grp in ['weak','mid','strong']:
 for p in ['hco_avg','v46']:
  z=[r for r in base if r['partner_tier']==grp]
  print(grp,p,'hero head, partner head change pp',*[ci(z,lambda r:100*((games[r['deal_idx'],r['shift'],p,'v51'][col]=='1')-(games[r['deal_idx'],r['shift'],p,'a100'][col]=='1'))) for col in ('hero_rank','partner_rank')])
print('threshold',sum(float(x['sel_delta_g'])>0 for x in cf),sum(float(x['sel_delta_g'])>0.15 for x in cf))

