"""Two active seats only. All opponent cards are deduced from the public prefix."""
import csv, json, collections, importlib.util
from pathlib import Path
from functools import cache
O=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("rules",O.parents[1]/"guandan/engine/python_rules.py")
rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
def cv(t):return t.replace('大王','HR').replace('小王','SB').replace('10','T')
def hand(t):return tuple(sorted(cv(t).split()))
def remove(h,c):
 a=list(h)
 for x in c:a.remove(x)
 return tuple(a)
@cache
def leads(h):
 acts=rules.first_actions(h,0,level)
 # For these small sets all generated plays are kept, including different suits.
 return tuple(sorted(set((t,v,tuple(sorted(c))) for t,v,c in acts),key=lambda a:(-len(a[2]),a)))
@cache
def choices(h,prev):
 if not prev:return leads(h)
 return tuple(a for a in leads(h) if rules.can_beat([a[0],a[1],list(a[2])],[prev[0],prev[1],list(prev[2])],level))+(None,)
def value(h,o,a):
 if not a:return not win(o,h,None)
 if len(a[2])==len(h):return True
 return not win(o,remove(h,a[2]),a)
@cache
def win(h,o,prev):
 return any(value(h,o,a) for a in choices(h,prev))
def describe(a):return ' '.join(a[2]) if a else 'PASS'
rows=list(csv.DictReader((O/'actions.csv').open(encoding='utf-8-sig')))
out=[]
for game in sorted(set(i['id'] for i in rows)):
 leads.cache_clear();choices.cache_clear();win.cache_clear()
 deck=tuple(sorted([s+t for s in 'SHCD' for t in 'A23456789TJQK']*2+['HR','HR','SB','SB']))
 for r in [i for i in rows if i['id']==game]:
  if r['free']=='True':prev=None;owner=None
  if r['who']=='我':level=cv(r['level'])
  c=hand(r['actual']) if r['actual']!='过' else ()
  if r['who']=='我' and json.loads(r['before']).count(0)==2 and int(r['mate'])==0 and owner!='友':
   h=hand(r['hand']);o=remove(deck,h)
   data=[(a,value(h,o,a)) for a in choices(h,prev)]
   actual=[v for a,v in data if (a[2] if a else ())==c]
   assert len(set(actual))==1,(r,actual)
   moves=[describe(a) for a,v in data if v]
   out.append(dict(game=r['game_id'],id=game,idx=r['idx'],mine=' '.join(h),deduced=' '.join(o),level=level,prior=describe(prev) if prev else 'lead',actual=r['actual'],force_third=int(actual[0]),alternatives=len(data),winning_count=len(moves),winning=moves,miss=int(not actual[0] and bool(moves))))
   print(game,r['idx'],o,r['actual'],int(actual[0]),len(moves),len(data),moves[:4])
  if c:
   deck=remove(deck,c);owner=r['who']
   if json.loads(r['after']).count(0)==2 and int(json.loads(r['after'])[2])==0 and r['who']!='友':
    level=cv(next(i['level'] for i in rows if i['id']==game and i['who']=='我'))
    # Exact public pattern, no look-ahead.
    kind={1:'Single',2:'Pair',3:'Trips',4:'Straight',5:'ThreeWithTwo',6:'ThreePair',7:'TwoTrips',8:'Bomb',9:'StraightFlush',10:'Bomb'}[int(r['combo'])]
    cand=[a for a in leads(c) if a[2]==c and a[0]==kind]
    assert len(cand)==1,(r['idx'],kind,cand)
    prev=cand[0]
with (O/'duel.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print(len(out),sum(i['miss'] for i in out))


# Independently test the two highlighted states, and emit response certificates.
def reset(rank):
 global level
 level=rank
 for f in (leads,choices,win):f.cache_clear()
reset('J')
e=next(x for x in out if x['id']=='1739' and x['idx']=='74')
h,o=hand(e['mine']),hand(e['deduced'])
assert len(h)==10 and len(o)==7 and e['winning']==['PASS']
for a in sorted(leads(o)):
 rest=remove(o,a[2])
 good=[describe(z) for z in choices(h,a) if value(h,rest,z)]
 assert good
 print(describe(a),'->',good[:3])
e=next(x for x in out if x['id']=='1753' and x['idx']=='85')
assert e['winning_count']==0 and e['deduced']=='H5 H7 H8 H9 HJ'


