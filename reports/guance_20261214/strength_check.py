from deal_check import O,read,deals,score,deck,L
import collections,itertools,statistics as st,math,importlib.util,json,csv
C=collections.Counter
s=importlib.util.spec_from_file_location('rules',O.parents[1]/'guandan/engine/python_rules.py')
rules=importlib.util.module_from_spec(s);s.loader.exec_module(rules)
def exact(n,k):
 p=[math.comb(54,j)*math.comb(54,6-j)/math.comb(108,6) for j in range(7)]
 a=[1.]
 for _ in range(n):
  b=[0.]*(len(a)+6)
  for i,x in enumerate(a):
   for j,y in enumerate(p):b[i+j]+=x*y
  a=b
 assert abs(sum(a)-1)<1e-9
 return sum(a[:k+1])
def label(x):return x.replace('10','T').replace('JOKER_BIG','HR').replace('JOKER_SMALL','SB')
def summarize(r):
 p=json.loads((L/'replays'/r['replay_rel_path']).read_bytes())
 f,g=deals(r,False)
 v=int(p['level']);level='A23456789TJQK'[v-1];m=p['my_seat']
 h=[label(x) for x in p['my_initial_hand_labels']]
 init=C(x[1] for x in h if x!='H'+level and x not in ('HR','SB'))
 groups={k for k in init if init[k]>=4};broken=set();stats=C()
 for i,a in enumerate(p['actions']):
  if not i or p['actions'][i-1]['trick']!=a['trick']:target=owner=None
  cards=[label(x) for x in a['labels']]
  bomb=a.get('combo_type',0)>=8
  if a['player']==m:
   natural=C(x[1] for x in h if x!='H'+level)
   if cards:
    for k in groups:
     if not bomb and natural[k]>=4 and any(c[1]==k and c!='H'+level for c in cards) and natural[k]-sum(c[1]==k and c!='H'+level for c in cards)<4:
      broken.add(k)
   legal=rules.first_actions(h,0,level)
   has=any(z[0] in ('Bomb','StraightFlush','FourKings') and (not target or rules.can_beat(z,target,level)) for z in legal)
   assert not bomb or has,(r['id'],i)
   if has:
    phase='early' if len(h)>=18 else 'mid' if len(h)>=10 else 'late'
    stats[phase+'_opp']+=1;stats[phase+'_used']+=int(bomb)
    if owner is not None and (owner-m)%2 and 1<=left<=5:
     stats['urgent_opp']+=1;stats['urgent_pass']+=int(not cards);stats['urgent_bomb']+=int(bomb)
   for c in cards:h.remove(c)
  if cards:
   owner=a['player'];left=27-sum(len(x['cards']) for x in p['actions'][:i+1] if x['player']==owner)
   target=rules._canonicalize_action(['StraightFlush' if a.get('combo_type')==9 else 'FourKings' if set(cards)=={'SB','HR'} else 'Bomb','',cards],level) if bomb else None
   assert not bomb or target
 # verify team totals independently from all revealed opponent cards and terminal leftovers
 team=lambda c:(c&15) in (14,15) or (c&255)==32+v
 count=sum(f[3:6]+g[3:6])
 if any(x['player']==(m+2)%4 for x in p['actions']):
  shown=sum(team(c) for a in p['actions'] if (a['player']-m)%2 for c in a['cards'])
  if sum(len(a['cards']) for a in p['actions'] if (a['player']-m)%2)==54:assert count==6-shown
 return dict(id=r['id'],version=r['model_sha256'][:8],game_id=r['game_id'],self=f[0]/100,partner=g[0]/100,us=count,t_weak=int(g[1]),our_jokers=sum(f[4:6]+g[4:6]),our_wild=f[3]+g[3],natural=len(groups),broken=len(broken),G=int(r['G']),net=int(r['net_bean_delta']),**stats)
rows=[summarize(r) for r in read('middle') if r['public_sha']]
with (O/'strength_history.csv').open('w',encoding='utf-8-sig',newline='') as stream:
 w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
for name,z in [('latest',rows[-21:]),('previous',rows[:-21]),('all',rows),('weak',[x for x in rows[-21:] if x['t_weak']]),('other',[x for x in rows[-21:] if not x['t_weak']]),('prior weak',[x for x in rows[:-21] if x['t_weak']]),('prior other',[x for x in rows[:-21] if not x['t_weak']])]:
 n=len(z);k=sum(x['us'] for x in z)
 print(name,n,'mean score',*[round(st.mean(x[j] for x in z),3) for j in ('self','partner')],'control',k,3*n,round(exact(n,k),6),'wins,dl,net',sum(x['G']>0 for x in z),sum(x['G']==-4 for x in z),sum(x['net'] for x in z))
 print({j:sum(x.get(j,0) for x in z) for j in w.fieldnames[6:]+[] if j not in ('net','G')})
print('broken',[(x['game_id'],x['broken']) for x in rows[-21:] if x['broken']])


