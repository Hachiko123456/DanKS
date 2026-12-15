"""Use archived non-sealed Dev scores only. No model or training imports."""
import ast,csv,math,json
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent
root=O.parents[1]
src=root/'versions/v5/DanKS_v5'
dev=root/'runs/v51_u0080_solo_dev'
data=np.load(dev/'deals.npz',allow_pickle=False)
assert set(data['seed'])==set(range(600000000,600000500))
assert all(np.all(np.bincount(d.ravel(),minlength=54)==2) for d in data['dealt'])
s=data['strengths'][:,[0,3,2,1]]
p=data['strengths'][:,[2,1,0,3]]
print('percentiles',np.percentile(s,[10,25,33,50,67,75,90]),'r',np.corrcoef(s.ravel(),p.ravel())[0,1])
def grade(path):
 b=np.load(path,allow_pickle=False)
 order=b['order'].astype(int)
 assert order.shape==(500,4,4) and np.all(np.sort(order,axis=-1)==np.arange(4))
 first=order[:,:,0];pos=np.argmax(order==(first^2)[:,:,None],axis=-1)
 g=np.where(first%2==0,1,-1)*np.array([0,4,2,1])[pos]
 assert np.array_equal(g,b['g'])
 return g
def read(name):
 with (O/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
live=read('deal_check.csv')
j=json.loads((dev/'solo.json').read_text())
assert j['split']=='dev'
lineups={}
for name,tag,match in [('RoomAvg','v46_hco_avg','pAvg_oV46'),('V4.6','v46_v46','pV46_oV46')]:
 a,b=(grade(dev/(k+'_'+tag+'.npz')) for k in ['cand','a100'])
 assert abs((a-b).mean()-j['primary']['by_slice'][match]['paired_cand_minus_a100']['delta_ev']['mean'])<1e-5
 lineups[name]=a,b
def ci(x,mask):
 counts=mask.sum(axis=1); n=counts.sum(); keep=counts>0; size=keep.sum()
 totals=(x*mask).sum(axis=1)
 mu=totals.sum()/n
 se=np.sqrt(size/(size-1)*np.sum((totals-mu*counts)**2))/n
 return mu,se,mu-1.96*se,mu+1.96*se
rows=[]
for lo in [3.5,3.8,4.0]:
 def code(x):return np.digitize(x,[lo,5.5])
 groups=code(s)*3+code(p)
 real=code([float(x['score']) for x in live])*3+code([float(x['mate_score']) for x in live])
 labels=['弱弱','弱中','弱强','中弱','中中','中强','强弱','强中','强强']
 bins={label:(k,) for k,label in enumerate(labels)}
 bins.update(遗漏=(1,3,5,7),友弱=(0,3,6),全体=tuple(range(9)))
 for label,codes in bins.items():
  mask=np.isin(groups,codes)
  z=[r for r,k in zip(live,real) if k in codes]
  for who,(a,b) in lineups.items():
   d,se,left,right=ci(a-b,mask)
   ratio=np.sqrt(ci(a,mask)[1]**2+ci(b,mask)[1]**2)/se
   rows.append(dict(low=lo,stratum=label,partner=who,opp='V4.6',n_deals=mask.any(axis=1).sum(),n_rot=mask.sum(),candidate=a[mask].mean(),base=b[mask].mean(),delta=d,se=se,lo95=left,hi95=right,indep_over_paired_se=ratio,dl_cand=(a[mask]==-4).mean(),dl_base=(b[mask]==-4).mean(),live_n=len(z),live_ids=[i['id'] for i in z],live_net=sum(int(i['net']) for i in z)))
   if lo==3.5 and label in ('中弱','弱弱','友弱','全体','强弱','遗漏'):print(label,who,mask.any(axis=1).sum(),mask.sum(),np.round([d,left,right,ratio],4),len(z),rows[-1]['live_net'])
  if lo==3.5 and label in ('友弱','全体','中弱'):
   print('interaction',label,np.round(ci(lineups['RoomAvg'][0]-lineups['RoomAvg'][1]-lineups['V4.6'][0]+lineups['V4.6'][1],mask),4))
with (O/'partner_dev_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
assert len(rows)==72 and sum(r['n_rot'] for r in rows[:18:2])==2000
# Execute only the checked-in, side-effect-free candidate selector and its schema constants.
env={'np':np}
tree=ast.parse((src/'core/schema.py').read_text(encoding='utf8'))
for node in tree.body:
 if isinstance(node,ast.AnnAssign) and node.target.id in ('ACTION_KINDS','ACTION_OFFSET_KIND_OH','STATE_COL_CTRL_OPP_LE5'):
  env[node.target.id]=ast.literal_eval(node.value)
for node in tree.body:
 if isinstance(node,ast.AnnAssign) and node.target.id.startswith('KIND_') and node.target.id.endswith('_IDX') and isinstance(node.value,ast.Subscript):
  env[node.target.id]=env['ACTION_KINDS'].index(ast.literal_eval(node.value.slice))
tree=ast.parse((src/'rl/train_counterfactual_pi_m4.py').read_text(encoding='utf8'))
select=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='select_clean_candidates_v5')
exec(compile(ast.Module(body=[select],type_ignores=[]),'<M4 select>','exec'),env)
def choose(urgent,ref,k):
 x=np.zeros((8,144));sv=np.zeros(606)
 sv[env['STATE_COL_CTRL_OPP_LE5']]=urgent
 for i,name in enumerate(['Single']*5+['PASS','Bomb','StraightFlush']):
  x[i,env['ACTION_OFFSET_KIND_OH']+env['ACTION_KINDS'].index(name)]=1
 return env['select_clean_candidates_v5'](-np.arange(8.),x,False,state_vec=sv,lg_div1=ref,k_max=k)
crowded=np.array([1,2,3,9,8,0,-1,-2])
other=np.array([1,2,3,0,-2,-3,-1,8])
assert choose(1,crowded,6)==[0,1,2,3,4,5]
assert choose(1,None,6)==[0,1,2,5,6,3]
assert 6 not in choose(0,None,6)
assert 7 in choose(0,other,6)
print('M4: 4 synthetic assertions passed')

# Verify candidate presence and the temperature-1 softmax illustration using saved scores only.
actions=read('actions.csv')
for game,idx in [(3,66),(15,71),(21,64),(21,66),(21,69),(21,72)]:
 row=next(r for r in actions if r['game_id']==f'game-{game:04d}' and int(r['idx'])==idx)
 assert row['top1']==row['actual']=='过'
 prob=1/sum(math.exp(float(row['logit'+str(k)])-float(row['logit1'])) for k in range(1,6) if row['logit'+str(k)])
 print(game,idx,row['top2'],round(prob,4))
 if game==21 and idx in [66,69]:
  assert not row['top4'] and prob>.97
  assert sorted(row['hand'].split())==sorted('S4 C4 C4 D4 D4 S5 S8'.split())
  assert row['level']=='10' and row['last'].endswith('8')
# A single root action and one raised card set can have multiple physical encodings.
assert len(set(x['id'] for x in live))==len(live)==21
assert np.allclose((s[:,[2,3,0,1]]-p),0)
print('Checks complete')
