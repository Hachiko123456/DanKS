"""Read-only summary checks and schedule reconstruction, no rollout, training or model loading."""
from pathlib import Path
import json,ast,collections,types
import numpy as np
O=Path(__file__).resolve().parent
R=O.parents[1]
D=O.parent/'guance_v51_middle_independent_20261214/stage2_temp_ablation'
J=json.loads((D/'partner_adv_bias_audit.json').read_bytes())
P=R/'runs/v52_stage2_temp_ablation_s1/out'
for k,d in J.items():
 g=d['by_partner'];c=d['cell_stats_20']
 n=d['u05_n_decision_steps']
 assert sum(v['cur_norm_adv']['n_steps'] for v in g.values())==sum(c['cell_sizes'].values())==n
 def mean(f):return sum(z[f]['mean']*z[f]['n_steps'] for z in g.values())/n
 mu=mean('cur_norm_adv')
 r2=100*sum((z['cur_norm_adv']['mean']-mu)**2*z['cur_norm_adv']['n_steps'] for z in g.values())/n/d['cur_std']**2
 assert abs(r2-d['partner_r2_cur_norm_adv_pct'])<0.0006
 print(k,'R2 pct',r2,'cells',len(c['cell_sizes']),'early',[(p,z['cur_norm_adv']['mean'],z['testc_norm_adv']['mean']) for p,z in d['by_phase']['early_0_5'].items()])
 for v in g.values():
  assert abs(v['return_G']['mean']-v['oracle_v_G']['mean']-4*v['raw_adv']['mean'])<.00004
 f=next(P.glob('*'+k+'*/ppo_metrics.jsonl'))
 rows=[json.loads(x) for x in f.read_text().splitlines()]
 print('warmup games, local vs cloud',sum(x['games'] for x in d['warmup_logs']),sum(x['batch_games'] for x in rows[:4]))
 print('warmup pre_mc end local vs cloud',d['warmup_logs'][-1]['oracle_ev_pre_mc'],rows[3]['oracle_ev_pre_mc'])
print('schedule-only, assuming two pinned entries persist')
# Isolate the pure schedule function; symbolic constant values keep labels, not engine slot ids.
tree=ast.parse((R/'versions/v5/DanKS_v5/rl/train_ppo_warmstart_v50.py').read_text(encoding='utf-8-sig'))
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='build_sparring_episode_specs')
env={n.id:n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and n.id.isupper()}
env['np']=np
exec(compile('from __future__ import annotations\n'+ast.unparse(fn),'<schedule>','exec'),env)
def plan(warm):
 rng=np.random.default_rng(20261215+37)
 start=1
 logs=[]
 for j in range(5):
  specs,_=env['build_sparring_episode_specs'](num_games=warm if j<4 else 1024,start_episode_id=start,rng=rng,mode_scheduler=None,active_pfsp=[(slot,types.SimpleNamespace(pinned=True,entry_id=slot)) for slot in ['PFSP_A100','PFSP_WINNER']],has_v46=True,has_fabledan=True,v5_current_temp=.75,training_mode='solo',frozen_anchor_slot=3)
  start+=len(specs);logs.append(specs)
 return logs
a=plan(512);b=plan(1024)
for name,q in [('local u05',a[4]),('cloud u05',b[4])]:
 print(name,'partner',collections.Counter(r['seat_slot_id'][2] for r in q))
 print(name,'opp',collections.Counter(r['seat_slot_id'][1] for r in q))
 print(name,'buckets',collections.Counter(r['opponent_bucket'] for r in q))
assert collections.Counter(r['seat_slot_id'][2] for r in a[4])=={'SLOT_V5_HCO_AVG':384,'SLOT_V5_HCO_WINNER':262,'SLOT_V46_CHAMP':187,3:191}
for j,x in enumerate(b):
 print('local u05 shared seeds with cloud batch',j+1,len({r['seed'] for r in a[4]} & {r['seed'] for r in x}))


