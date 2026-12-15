"""Audit local Stage 2.1 outputs. No training, inference, downloads or held-out deals."""
from pathlib import Path
import json,statistics as st,math,hashlib,csv
O=Path(__file__).resolve().parent
D=O.parents[1]/'runs/v52_stage2_temp_ablation_s1/out'
def read(f):return json.loads(f.read_bytes())
s=read(D/'stage2_step21_summary.json')
assert s['status']=='COMPLETED'
p,c=[read(D/f'eval_615m_{k}_s20261215.json') for k in ['primary','curve']]
paths=sorted(D.glob('*/manifest.json'))
assert len(paths)==2
a,b=map(read,paths)
assert {k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}=={'timestamp_utc','hco_avg_temp'}
assert (a['hco_avg_temp'],b['hco_avg_temp'])==(.7,.3)
assert p['weights_sha256']['a100']==a['weights_sha256']['bc_init_ckpt']
assert s['control']['policy_path_fingerprint_init']==s['test_a']['policy_path_fingerprint_init']
print('initial policy fingerprint matches. Manifest differences: timestamp and temperature')
for r in [p,c]:
 assert r['seed_base']==615000000 and r['n_games_per_candidate']==16*r['n_deals']
 print('N',r['n_deals'],r['n_games_per_candidate'])
 for name,case in r['candidates'].items():
  z=case['pooled_4slice']
  assert abs(st.mean(x['ev']['mean'] for x in case['by_slice'].values())-z['ev']['mean'])<.000011
  if name=='a100':continue
  assert abs(z['ev']['mean']-r['candidates']['a100']['pooled_4slice']['ev']['mean']-r['paired_vs_a100'][name]['pooled_4slice']['delta_ev']['mean'])<.000011
tele=[]
for path,lbl in zip(paths,['control','test_a']):
 d=path.parent
 for i in [10,20,30,40]:
  f=d/f'deploy_actor_u00{i}.pt'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==(p if i==40 else c)['weights_sha256'][f'{lbl}_u{i}']
 rows=[json.loads(line) for line in (d/'ppo_metrics.jsonl').read_text().splitlines()]
 assert len(rows)==44 and all(r['is_finite'] and r['watchdog_action']=='continue' for r in rows)
 assert all(r['batch_games']==1024 for r in rows)
 act=[r for r in rows if r['actor_minibatches_applied']>0];tele.append(act)
 assert [r['actor_updates_since_unfreeze'] for r in act]==list(range(1,41))
 print(lbl,'n_steps,decision_steps,mini,skips',*[sum(x[k] for x in act) for k in ['num_steps','num_decision_steps','actor_minibatches_applied','scaler_skipped_minibatches']], 'all skips',sum(x['scaler_skipped_minibatches'] for x in rows))
 print('deploy-only audit: no per-step raw_adv or old values in logged update rows',not any('raw_adv' in k for k in rows[-1]))
print('8/8 file hashes verified')
for k in ['ref_kl','oracle_ev_pre_mc','v_pub_ev','belief_loss','rollout_v46_wr']:
 avg=[st.mean(r[k] for r in z) for z in tele]
 print(k,*avg,avg[1]-avg[0])
x=p['direct_test_a_minus_control']
out=[]
for key,block in [('all',x['pooled_4slice']),('avg',x['pooled_room_avg']),*x['by_slice'].items()]:
 def case(name):return p['candidates'][name]['pooled_4slice' if key=='all' else 'pooled_room_avg'] if key in ['all','avg'] else p['candidates'][name]['by_slice'][key]
 for k in ['ev','dl_pct','high_mult_dl_pct','s5_ev','pmid_ev','middle_sym_2x','middle_2x4x_cap17_5']:
  econ=k.startswith('middle')
  scores=[(case(h)['econ'][k] if econ else case(h)[k])['mean'] for h in ['a100','control_u40','test_a_u40']]
  comparison=block['delta_econ'][k] if econ else block['delta_'+k]
  assert abs(scores[2]-scores[1]-comparison['mean'])<.00002
  factor=4000 if econ else 1
  out.append(dict(group=key,metric=k,deals=comparison['n_deals'],a100=scores[0]*factor,control=scores[1]*factor,test_a=scores[2]*factor,delta=comparison['mean']*factor,low=comparison['ci95'][0]*factor,high=comparison['ci95'][1]*factor))
 if key in x['by_slice']:
  e=block['delta_ev']
  print(key,e['mean'],e['ci95'],'approx p and Bonferroni(4)',(pv:=math.erfc(abs(e['mean']/e['se'])/math.sqrt(2))),min(1,pv*4))
with (O/'step21_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
 w=csv.DictWriter(stream,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('PASS',len(out),'summary differences')

