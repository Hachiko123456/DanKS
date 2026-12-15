"""Read-only checks on existing live data and re-pricing of already generated, non-sealed games."""
from pathlib import Path
import numpy as np,sqlite3,csv,math,json,collections
O=Path(__file__).resolve().parent
other=O.parent/'guance_v51_middle_independent_20261214'
db=sqlite3.connect(Path('D:/project/guance/local_data/data/guance.db').as_uri()+'?mode=ro',uri=True)
db.execute('PRAGMA query_only=ON');db.row_factory=sqlite3.Row
def interval(x,ids):
 _,indices=np.unique(ids,return_inverse=True)
 n=len(set(ids));mu=x.mean()
 if n<2:return (mu,None,None)
 ci=1.95996*math.sqrt(n/(n-1)*sum(np.bincount(indices,weights=x-mu)**2))/len(x)
 return tuple(round(k,6) for k in (mu,mu-ci,mu+ci))
out=[]
def test(name,z,cap=False):
 ident,t,m,g,fee=map(np.array,zip(*z))
 def net(s):
  val=s*m*g
  if cap:val=np.clip(val,-17.5,17.5)
  return val-fee
 a=np.where(t>=7.3,2,1);b=np.where(t>=7.3,4,np.where(t>=6.,2,1))
 x=net(a);y=net(b);w=net(np.where(t>=6.,2,1))
 ci=interval(y-x,ident)
 r=dict(group=name,n=len(x),units=len(set(ident)),changed=int(sum(a!=b)),new_4x=int(sum(b==4)),base_B=x.mean(),new_B=y.mean(),gain_B=ci[0],lo=ci[1],hi=ci[2],from_2x_B=(w-x).mean(),from_4x_B=(y-w).mean(),sd0=x.std(ddof=1),sd1=y.std(ddof=1),loss8_base=int(sum(x<=-8)),loss8_new=int(sum(y<=-8)))
 out.append(r);print(name,len(x),r['changed'],r['new_4x'],np.round([x.mean(),y.mean(),(w-x).mean(),(y-w).mean()],4),ci,r['loss8_base'],r['loss8_new'])
 return y-x
for room in ['classic_middle','classic_entry']:
 z=[];groups=collections.defaultdict(list)
 for r in db.execute("select * from matches where id<=1757 and room_tag=? order by started_at,id",(room,)):
  m=[int(i) for i in r['table_double_mults'].split(',')];seat=r['my_seat']
  o=[m[seat-1],m[(seat+1)%4]]
  # signed multiplier from rank pair, including losses
  g={(1,2):4,(1,3):2,(1,4):1,(2,3):-1,(2,4):-2,(3,4):-4}[tuple(sorted([r['my_rank'],r['partner_rank']]))]
  assert abs(g)==r['grade_multiplier'] and (g>0)==bool(r['won'])
  groups[max(o)].append(r)
  if r['opening_strength'] is not None:z.append((r['session_id'],r['opening_strength'],sum(o)/2,g,r['room_ticket']/r['room_base_score'],r['id'],r['net_bean_delta']/r['room_base_score']))
 for k,gp in sorted(groups.items()):print(room,k,len(gp),sum(x['won'] for x in gp),sum(x['net_bean_delta'] for x in gp)/len(gp))
 ids=list(dict.fromkeys(v[0] for v in z));test_ids=ids[int(len(ids)*.6):]
 hold=[x for x in z if x[0] in test_ids]
 test(room+'_all_scored',[a[:5] for a in z])
 delta=test(room+'_holdout',[a[:5] for a in hold])
 print('actual mean',np.mean([a[-1] for a in hold]),'naive CI',interval(delta,range(len(delta))))
 if room=='classic_middle':
  for sid in test_ids:test('session_'+sid[8:15],[a[:5] for a in hold if a[0]==sid])
  test('middle_capped',[a[:5] for a in hold],True)
  print('changed',[(a[5],a[1],a[2],a[3],d) for a,d in zip(hold,delta) if d])
  assert len(hold)==45 and abs(delta.mean()-1/30)<1e-6
 else:assert len(hold)==368 and abs(delta.mean()-.61685)<1e-5
for domain,f in [('610M','diag_610m/out_formal_610000000_2000/games.csv'),('620M','exp_bomb_620m/out_formal_620000000_2000/games.csv')]:
 pools=collections.defaultdict(list)
 with (other/f).open(encoding='utf-8-sig',newline='') as stream:
  for r in csv.DictReader(stream):
   if domain=='620M' and r['arm']!='baseline':continue
   group=(r['hero']+'_'+r['partner']) if domain=='610M' else r['env']
   d=int(r['deal_idx']);a=float(r['self_os']);b=float(r['partner_os'])
   m=sum(4 if v>=7.3 else 2 if v>=5.5 else 1 for v in [float(r['left_os']),float(r['right_os'])])/2
   for t in ([a,b] if group=='dual_v46' else [a]):
    pools[group].append((d,t,m,int(r['g']),.15))
 for k,z in pools.items():
  assert len(z)==8000 and len(set(r[0] for r in z))==2000
  test(domain+'_'+k,z,True)
with (O/'offline_multiplier_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

with (O/'middle.csv').open(encoding='utf-8-sig') as f:
 refs=[x for x in csv.DictReader(f) if x['public_sha']]
assert len(refs)==121
for r in refs:
 raw=(Path('D:/project/guance/local_data/replays')/r['replay_rel_path']).read_bytes()
 p=json.loads(raw)
 assert p['episode_id']==r['episode_id']
 seen={v['seat']:v['mult'] for v in p['table_economics']['double_timeline']}
 assert [seen.get(i) for i in range(4)]==list(map(int,r['table_double_mults'].split(',')))
print('timeline matches settlement',len(refs))
