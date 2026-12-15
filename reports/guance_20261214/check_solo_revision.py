"""Read-only checkpoint metadata and training-budget verification. No evaluation deals."""
from pathlib import Path
import json,math,statistics
import torch
base=Path(__file__).resolve().parents[2]/'runs/v51_step3_kaggle_out/out'
paths=sorted((base/'solo_20k_s1').glob('deploy_actor_u*.pt'))
assert len(paths)==3
for f in paths:
 d=torch.load(f,map_location='meta',weights_only=True)
 keys=list(d['state_dict'])
 assert d['deploy_only'] and not any('oracle_critic' in k for k in keys)
 print(f.name,len(keys),'v_pub keys',sum('v_pub_head' in k for k in keys))
for exp,n in [('solo_20k_s1',40),('dual_50k_s1',80)]:
 rows=[json.loads(r) for r in (base/exp/'ppo_metrics.jsonl').read_text().splitlines()]
 rows=[r for r in rows if r.get('actor_minibatches_applied',0)>0 and r['actor_updates_since_unfreeze']<=n]
 assert [r['actor_updates_since_unfreeze'] for r in rows]==list(range(1,n+1))
 print(exp,{k:sum(r[k] for r in rows) for k in ['batch_games','num_steps','num_decision_steps','actor_minibatches_applied']})
normal=statistics.NormalDist()
for se in [.018]:
 for delta in [.04,.05]:
  z=normal.inv_cdf(.975)
  power=normal.cdf(delta/se-z)+normal.cdf(-delta/se-z)
  print('hypothetical',se,delta,'power',round(power,4),'n80',math.ceil(1000*(se*(z+normal.inv_cdf(.8))/delta)**2))

