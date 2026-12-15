"""Read-only design checks. No policy inference or training."""
from pathlib import Path
import numpy as np
import sys, hashlib, json
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'versions/v5'))
from DanKS_v5.rl import eval_acceptance as ev
from DanKS_v5.rl.pareto_gate import make_deals_v5
ref=root/'runs/v51_u0080_solo_dev'
meta=json.loads((ref/'inputs.json').read_text(encoding='utf8'))
weights={'cand':root/'runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt',
'a100':ev.DEFAULT_A100_CKPT,'v46_champ':ev.DEFAULT_V46_CKPT,'hco_avg':ev.DEFAULT_HCO_AVG_CKPT}
for key,path in weights.items():
 k=key if key=='cand' else 'bc_init_ckpt' if key=='a100' else key+'_ckpt'
 assert ev._file_sha256(path)==meta['sha256'][k],key
print('4 checkpoint hashes OK. Evaluator',ev._file_sha256(Path(ev.__file__)),'old',meta['evaluator'])
def digest(d):
 return hashlib.sha256(bytes([d['lvl_idx'],d['fp']])+d['dealt'].tobytes()).digest()
old=np.load(ref/'deals.npz',allow_pickle=False)
assert len(old['seed'])==500 and max(old['seed'])<610000000
def sig(x):return tuple(sorted(tuple(sorted(s)) for s in x))
prior=set(map(sig,old['dealt']))
base=610000000
deals=make_deals_v5(base,2000)
smoke=make_deals_v5(610010000,50)
assert len(set(sig(d['dealt']) for d in deals+smoke)|prior)==2550
assert all(np.all(np.bincount(d['dealt'].ravel(),minlength=54)==2) for d in deals+smoke)
assert [digest(d) for d in smoke]==[digest(d) for d in make_deals_v5(610010000,50)]
print('deal manifest sha256 (level,first,4x27 uint8 per deal, hash of concatenated digests)',hashlib.sha256(b''.join(map(digest,deals))).hexdigest())
for name,batch in [('smoke',smoke),('1500',deals[:1500]),('2000',deals)]:
 st=np.array([d['strengths'] for d in batch])
 assert np.array_equal(st,np.stack([ev._deal_strengths_4(d) for d in batch]))
 h=st[:,[0,3,2,1]];p=st[:,[2,1,0,3]];l=st[:,[1,0,3,2]];r=st[:,[3,2,1,0]]
 z=np.digitize(h,[3.5,5.5])*3+np.digitize(p,[3.5,5.5])
 def mult(a):return np.where(a>=7.3,4,np.where(a>=5.5,2,1))
 M=(mult(l)+mult(r))/2
 print(name,'rotations,unique-deals; enemy raise and high-M counts')
 for k in range(9):
  mask=z==k
  print(k+1,mask.sum(),mask.any(axis=1).sum(),(M[mask]>1).sum(),(M[mask]>=2).sum())
 print('all,any raise,M>=2, S>1',M.size,(M>1).sum(),(M>=2).sum(),(h>=7.3).sum())
 if name=='smoke':
  cpp=ev.native_bridge.require_native_module()
  for i,d in enumerate(batch):
   for shift in range(4):
    t=cpp.FastTable(512);t.reset_from_hands(d['lvl_idx'],d['fp'],d['dealt'],shift)
    assert np.array_equal(t.hands_54(),np.stack([np.bincount(d['dealt'][(s-shift)%4],minlength=54) for s in range(4)]))
    assert t.first_player==(d['fp']+shift)%4
    assert ev._mult_for_scenario(np.roll(st[i],shift),'middle_opp_2x4x',0)==(1+(h[i,shift]>=7.3),M[i,shift])
print('PASS. No policies run.')
