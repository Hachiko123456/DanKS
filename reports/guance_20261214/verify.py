from pathlib import Path
import sqlite3,json,collections,hashlib
L=Path('D:/project/guance/local_data')
db=sqlite3.connect((L/'data/guance.db').as_uri()+'?mode=ro',uri=True)
db.row_factory=sqlite3.Row
q=db.execute
q("PRAGMA query_only=ON")
q("BEGIN")
import csv,sys,math,statistics,itertools,functools,importlib.util
O=Path(__file__).resolve().parent
path=O.parents[1]/'guandan/engine/python_rules.py'
spec=importlib.util.spec_from_file_location('rules',path)
rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
def read(n):return list(csv.DictReader((O/(n+'.csv')).open(encoding='utf-8-sig')))
def convert(x):return x.replace('小王','SB').replace('大王','HR').replace('10','T')
C=collections.Counter
@functools.cache
def cost(hand,level):
 if not hand:return 0
 opts={tuple(sorted(a[2])) for a in rules.first_actions(hand,0,level) if hand[-1] in a[2]}
 return min(1+cost(tuple(sorted((C(hand)-C(k)).elements())),level) for k in opts)
l=read('ledger');a=read('actions');u=[r for r in a if r['who']=='我'];b=read('bombs')
raw=list(q("select * from matches where session_id=? and id<=1757 order by started_at",(l[0]['session_id'],)))
assert len(raw)==len(l)==21 and len(u)==437 and len(a)==1687 and len(b)==132
assert len(set(r['public_sha'] for r in l))==21
assert q('select count(*),count(distinct episode_id),count(distinct session_id||game_id) from matches where id<=1757').fetchone()[:]==(1006,)*3
nets=[];hits=0
for r,h in zip(l,raw):
 assert int(r['id'])==h['id'] and r['episode_id']==h['episode_id']
 m=h['my_seat'];p=json.loads((L/'replays'/h['replay_rel_path']).read_bytes())
 t=p['settlement'];s=t['table_double_mults']
 assert p['model']['model_id']==h['model_id'] and p['model']['model_version']==h['model_version']
 assert h['first_seat_rel']==['self','left','partner','right'][(h['first_seat']-m)%4]
 net=t['table_bean_deltas'][m]-600;nets.append(net)
 assert net==int(r['net_bean_delta'])==sum(int(r[k]) for k in 'base op own fee R'.split())
 assert int(r['formula'])==2000*int(r['G'])*s[m]*(s[m-1]+s[(m+1)%4])-600
 assert int(r['cum'])==sum(nets)
 aa=[i for i in a if i['id']==r['id']]
 assert [int(i['idx']) for i in aa]==list(range(len(p['actions'])))
 for i,v in enumerate(aa):
  assert sum(json.loads(v['after']))==108-sum(int(j['size']) for j in aa[:i+1])
  if i:assert v['before']==aa[i-1]['after']
  if v['who']=='我':
   assert v['top1']==v['actual'] or C(v['top1'].split())==C(v['actual'].split())
   assert len(v['hand'].split())==int(v['me'])
   if v['opt']:
    level=convert(v['level']);hand=tuple(sorted(convert(v['hand']).split()))
    assert cost(hand,level)==int(v['opt']),(r['id'],v['idx'])
    parts=json.loads(v['partition'])
    assert C(hand)==C(convert(c.replace('JOKER_BIG','大王').replace('JOKER_SMALL','小王')) for line in parts for c in line)
    for cards in parts:
     cards=convert(' '.join(cards).replace('JOKER_BIG','大王').replace('JOKER_SMALL','小王')).split()
     assert any(C(act[2])==C(cards) for act in rules.first_actions(cards,0,level))
    hits+=1
assert hits==142
assert sum(nets)==-90900 and min(sum(nets[i:j]) for i in range(21) for j in range(i+1,22))==-135800
assert [int(i['id']) for i in l if int(i['R'])]==[1719]
for g in read('groups'):
 x=[i for i in read('middle') if i['id'] in g['ids'].split()]
 assert len(x)==int(g['n'])
 if not x:continue
 y=[int(i['net_bean_delta']) for i in x]
 assert sum(y)==int(g['net_bean_delta_sum']) and sum(int(i['won']) for i in x)==int(g['wins'])
 if len(y)>1:assert abs(statistics.stdev(y)-float(g['net_bean_delta_sd']))<1e-6
print('PASS: 21 settlements, 1687 actions, 437 alignments, 142 exact endgames,',len(read('groups')),'groups, max drawdown & residual')

# Independent reduced game for game-0012 idx 74. No wilds. Ranks 6..J vs 9,Q,A,small joker.
from itertools import combinations
from functools import cache
valid=[]
def key(card):
 return {'6':6,'7':7,'8':8,'9':9,'T':10,'Q':12,'A':14,'J':15,'B':16}[card[1]]
@cache
def legal12(h):
 for_size=[]
 for k in (1,2,3,5,6):
  for cs in combinations(h,k):
   counts=C(map(key,cs));sizes=sorted(counts.values());mx=max(counts)
   if len(counts)==1 and k<=3:for_size.append((cs,k,mx))
   elif sizes==[2,3]:for_size.append((cs,5,next(q for q in counts if counts[q]==3)))
   elif sizes==[1]*5 and max(min(11,t) for t in counts)-min(counts)==4:
    assert all(t<=10 or t==15 for t in counts)
    for_size.append((cs,99 if all(x[0]=='H' for x in cs) else 10,11 if 15 in counts else mx))
   elif k==6 and sizes in ([2,2,2],[3,3]) and mx-min(counts)==len(counts)-1:for_size.append((cs,len(counts)+20,mx))
 return for_size
@cache
def search12(x,y,k,v):
 if k and not search12(y,x,0,0):return True
 for c,t,n in legal12(x):
  if k and not (t==99 or (t==k and n>v)):continue
  if len(c)==len(x) or not search12(y,tuple(i for i in x if i not in c),t,n):return True
 return False
x=tuple('H6 H7 H8 H9 HT C6 C8 D6 D8 CJ'.split());y=tuple('D9 S9 CQ DQ DA SA SB'.split())
assert not search12(y,x,0,0)
assert search12(y,x[:-1],1,15)
assert all(search12(y,tuple(i for i in x if i not in c),t,n) for c,t,n in legal12(x) if (t==1 and n>6) or t==99)
print('PASS: independent game 12, pass alone forces third',search12.cache_info())
other=O.parent/'guance_v51_middle_independent_20261214'/'LEDGER.csv'
if other.exists():
 source=list(csv.DictReader(other.open(encoding='utf-8-sig')))
 assert len(source)==21
 mapping=dict(db_id='id',started_at_utc='started_at',ended_at_utc='ended_at',actual_net='net_bean_delta',actual_gross='my_bean_delta',pure_BG='base',opp_dbl_BM1G='op',self_dbl_BS1MG='own',fee_negF='fee',residual_R='R',formula_net='formula',M_left='L',M_right='H',M_avg='M',eff_mult='SM',partner_mult='T',B='room_base_score',F='room_ticket',net_over_B='units',cum_net='cum',self_turns='turns',self_bombs='mybombs',top1_exact_matches='turns',hosted_actions='my_hosted_actions')
 mismatches=[];checks=0
 for row,r in zip(source,l):
  for k,v in row.items():
   target=mapping.get(k,k)
   if target not in r:continue
   checks+=1
   if v==r[target]:continue
   try:
    if float(v)==float(r[target]):continue
   except ValueError:pass
   if k=='bankruptcy_protected' and bool(int(v))==(r[target]=='True'):continue
   mismatches.append((row['seq'],k,v,r[target]))
 print('external ledger',checks,'checks',len(mismatches),'differences',mismatches[:5])

