"""Read-only scope and search eligibility audit of the proposed tiers, not a solver."""
from pathlib import Path
import sys,collections,csv,sqlite3,importlib.util,json
O=Path(__file__).resolve().parent
L=Path('D:/project/guance/local_data')
spec=importlib.util.spec_from_file_location('v3_info',O.parents[1]/'versions/v3pro/DanKSPro/endgame/information.py')
info=importlib.util.module_from_spec(spec);sys.modules[spec.name]=info;spec.loader.exec_module(info)
db=sqlite3.connect((L/'data/guance.db').as_uri()+'?mode=ro',uri=True)
db.row_factory=sqlite3.Row
db.execute('PRAGMA query_only=ON')
def cv(x):return x.replace('JOKER_SMALL','SB').replace('JOKER_BIG','HR')
def node(r,p,h,seen,counts,i):
 m=p['my_seat'];t=sum(counts);active=sum(v>0 for v in counts)
 worlds=info.count_hidden_hand_allocations(m,h,seen,counts)
 if active==2:assert worlds==1
 return dict(id=r['id'],session=r['session_id'],game=r['game_id'],room=r['room_tag'],idx=i,total=t,active=active,worlds=worlds,tier='L1' if active==2 else 'L2' if t<=16 and worlds<=128 else 'L3')
out=[];files=[];dbrows=list(db.execute('select * from matches where id<=1757 order by id'))
for r in dbrows:
 f=L/'replays'/(r['replay_rel_path'] or r['session_id']+'/'+r['game_id']+'.json')
 if not f.is_file():continue
 p=json.loads(f.read_bytes());m=p['my_seat'];files.append(r)
 h=list(map(cv,p['my_initial_hand_labels']));seen=[];counts=[27]*4
 for a in p['actions']:
  b=a['player'];c=list(map(cv,a['labels']))
  if b==m:
   if sum(counts)<=24:out.append(node(r,p,h,seen,counts,a['idx']))
   for x in c:h.remove(x)
  counts[b]-=len(c);seen.extend(c)
with (O/'proposal_coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for tag,fn in [('all',lambda r:True),('middle',lambda r:r['room_tag']=='classic_middle'),('latest',lambda r:r['id']>=1717)]:
 ids={r['id'] for r in files if fn(r)};x=[r for r in out if r['id'] in ids]
 print(tag,sum(fn(r) for r in dbrows),len(ids),len(x))
 for t in ('L1','L2','L3'):
  z=[r for r in x if r['tier']==t];print(t,len(z),len(set(v['id'] for v in z)))
print('L1 extensions',sum(r['tier']=='L1' and r['total']>16 for r in out))
print('cases',[(r['id'],r['idx'],r['tier'],r['worlds']) for r in out if (r['id'],r['idx']) in [(1739,74),(1753,85),(1757,64)]])
assert len(out)==2740 and len(files)==814


