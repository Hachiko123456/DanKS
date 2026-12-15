from pathlib import Path
import sqlite3,json,collections,hashlib
L=Path('D:/project/guance/local_data')
db=sqlite3.connect((L/'data/guance.db').as_uri()+'?mode=ro',uri=True)
db.row_factory=sqlite3.Row
q=db.execute
q("PRAGMA query_only=ON")
q("BEGIN")
import sys, math, csv, zipfile, itertools, statistics as st, datetime as dt, dataclasses
import numpy as np
from endgame import solve
sys.path.insert(0,str(L.parent/'src'))
from guance.domain.opening_strength import extract_opening_hand_features
O=Path(__file__).resolve().parent
root=O.parents[1]
sid='desktop-281bd6d5a70145ae9f123f5c0e860947'
C=collections.Counter
avg=st.mean
def sha(b):return hashlib.sha256(b).hexdigest()
def save(name,rows):
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def load(p):return json.loads(p.read_bytes())
def ids(s):return list(map(int,s.split(',')))
def run(seq,v):return max([len(list(g)) for x,g in itertools.groupby(seq) if x==v] or [0])
def sub(x,y):
 h=x.copy()
 for z in y:h.remove(z)
 return h
def fmt(x):return ' '.join(x).replace('JOKER_BIG','大王').replace('JOKER_SMALL','小王') or '过'
def card(a):return fmt(a['labels'])
def bucket(v):return '缺分' if v is None else '<3' if v<3 else '3–5' if v<5 else '5–7.3' if v<7.3 else '≥7.3'
def risk(x):
 y=np.cumsum([0]+[i['net_bean_delta'] for i in x]);d=np.maximum.accumulate(y)-y
 j=int(d.argmax());i=int(y[:j+1].argmax())
 return int(d[j]),x[i-1]['id'] if i else 0,x[j-1]['id'] if j else 0
def fp(p):
 a=p['actions']
 return sha(json.dumps([p['level'],[((i['player']-a[0]['player'])%4,sorted(i['labels'])) for i in a]]).encode())
allrows=[dict(r) for r in q("select * from matches where id<=1757 and room_tag='classic_middle' order by started_at")]
now=[r for r in allrows if r['session_id']==sid]
assert len(now)==21 and len(allrows)==154
for k in ['episode_id','started_at','id']:assert len({r[k] for r in allrows})==len(allrows)
hist=dict(q('select * from data_sync_history where id=3').fetchone())
imp=[dict(r) for r in q("select * from matches where imported_from=? and id<=1716",(hist['source_device_id'],))]
assert len(imp)==len(set(x['episode_id'] for x in imp))==json.loads(hist['summary_json'])['matches_added']==80
assert len(set(fp(load(L/'replays'/x['replay_rel_path'])) for x in imp))==80
mid=now[0]['model_id']
meta=dict(q("select * from model_metadata where model_id=?",(mid,)).fetchone())
delivery=root/'runs/v51_dual_onnx_delivery'/mid
ex=load(delivery/'export_verification.json')
assert sha(Path(ex['source_ckpt']).read_bytes())==ex['source_ckpt_sha256']
assert sha((delivery/ex['onnx_rel']).read_bytes())==sha((L/'models/catalog'/mid/ex['onnx_rel']).read_bytes())==meta['artifact_sha256']==ex['onnx_sha256']
logs=[json.loads(s) for p in (L/'logs').glob('guance.jsonl*') for s in p.read_text(encoding='utf8').splitlines() if s.startswith('{"time": "2026-12-14T0') and '2026-12-14T03:10:04'<=json.loads(s)['time']<'2026-12-14T04:20:21']
logacts=[r for r in logs if r['event']=='autoplay_action' and r.get('kind') in ('play','pass')]
print('log',C(r['event'] for r in logs),C(r.get('reason') for r in logs if r['event']=='autoplay_turn_wait'))
snap=[]
for f in sorted(L.glob('hand-cases/*.case')):
 with zipfile.ZipFile(f) as z:b=json.loads(z.read('manifest.json'))
 if b['created_utc_ms']>1797222021000:continue
 snap.append(dict(file=f.name,timeUTC=str(dt.datetime.fromtimestamp(b['created_utc_ms']/1000,dt.timezone.utc)),reason=b['reason'],session=b['session_id'],version=b['state_version'],vision=b['latest']['vision'].get('reason') or b['latest']['vision'].get('evidence_error')))
save('case_index',snap)
save('events',[{k:r.get(k) for k in ('time','event','reason','game_id','state_version','visible_cards','expected_cards','snapshot_file')} for r in logs if r['event'] in ('autoplay_turn_wait','autoplay_paused','autoplay_incident_snapshot','autoplay_disabled')])
print('cases',min(x['timeUTC'] for x in snap),max(x['timeUTC'] for x in snap))
replays={}
for r in allrows:
 m=r['my_seat']; mult=ids(r['table_double_mults']); delta=ids(r['table_bean_deltas'])
 s,l,t,h=[mult[(m+i)%4] for i in range(4)]
 B,F=r['room_base_score'],r['room_ticket']
 pair=tuple(sorted([r['my_rank'],r['partner_rank']]))
 G={(1,2):4,(1,3):2,(1,4):1,(2,3):-1,(2,4):-2,(3,4):-4}[pair]
 M=(l+h)/2
 assert (B,F,r['room_cap'])==(4000,600,70000)
 assert r['won']==(G>0) and r['grade_multiplier']==abs(G) and r['my_bean_delta']==delta[m]==r['net_bean_delta']+F
 assert (s,l,t,h)==tuple(r[k] for k in ['my_double_mult','opp_left_double_mult','partner_double_mult','opp_right_double_mult'])
 r.update(G=G,S=s,L=l,T=t,H=h,M=M,SM=s*M,front=int(r['first_seat_rel'] in ['self','partner']),opp=int(M>1),both=int(min(l,h)>1),leader_mult=mult[r['first_seat']],strength=bucket(r['opening_strength']),base=B*G,op=int(B*(M-1)*G),own=int(B*(s-1)*M*G),fee=-F,formula=int(B*s*M*G-F),R=int(delta[m]-B*s*M*G),units=r['net_bean_delta']/B)
 path=L/'replays'/(r['replay_rel_path'] or (r['session_id']+'/'+r['game_id']+'.json'))
 if path.is_file():
  p=load(path);r.update(public_sha=fp(p),replay_sha=sha(path.read_bytes()))
  if r in now:replays[r['id']]=p
assert len(replays)==21
pub=[r['public_sha'] for r in allrows if 'public_sha' in r]
assert len(set(pub))==len(pub)
print('public',len(pub),'historical missing',C(r['model_sha256'][:6] for r in allrows if 'public_sha' not in r))
save('middle',allrows)
acts=[];bombs=[];timeline=[];cum=peak=0
rel=['我','左','友','右']
def isbomb(x):return x.get('combo_type',0) in (8,9,10,11)
for r in now:
 p=replays[r['id']];A=p['actions'];D=p['decisions'];m=p['my_seat'];level=int(p['level']);gid=p['game_id'];num=int(gid[-2:])
 key=dict(id=r['id'],game_id=gid)
 assert all(r[k]==p[k] for k in ['game_id','session_id','episode_id','started_at','my_seat','first_seat','first_seat_rel'])
 r['end_lag_s']=(dt.datetime.fromisoformat(p['ended_at'])-dt.datetime.fromisoformat(r['ended_at'])).total_seconds()
 assert r['end_lag_s'] in (0,1)
 assert p['model']['model_sha256']==r['model_sha256']==ex['onnx_sha256'] and p['final_phase']=='settled'
 assert p['room']==dict(tag='classic_middle',base_score=4000,ticket=600,cap=70000)
 for k,v in p['settlement'].items():
  if k in r:assert (ids(r[k]) if isinstance(v,list) else r[k])==v,(gid,k,r[k],v)
 assert sum(p['settlement']['table_bean_deltas'])==0
 assert A[0]['player']==p['first_seat'] and len(A)==r['total_actions']
 feat=extract_opening_hand_features(p['my_initial_hand'],level)
 assert abs(feat.score-r['opening_strength'])<1e-5
 r.update(dataclasses.asdict(feat))
 tl=p['table_economics']['double_timeline'];j=next(i for i,a in enumerate(tl) if a['seat']==m)
 r.update(earlier_reports=[(a['rel_seat'],a['mult']) for a in tl[:j]],bankrupt=p['table_economics']['bankruptcy_protected'])
 for a in tl:timeline.append(dict(**key,**a))
 tt=[dict(x) for x in q('select * from turn_telemetry where session_id=? and game_id=? order by id',(sid,gid))]
 auto=[x for x in logacts if x.get('game_id')==gid]
 assert len(tt)==len(D)==len(auto)==sum(x['player']==m for x in A),(gid,len(tt),len(D),len(auto))
 hand=dict(zip(p['my_initial_hand'],p['my_initial_hand_labels']))
 n=[27]*4;used=set();firstout=None;lead=[];z=0;last=None;prev=-1;wontr=[];bs=[];finish=[];rows=[]
 def seat(x):return (x['player']-m)%4
 for i,a in enumerate(A):
  assert i==a['idx']
  b=seat(a);free=prev!=a['trick']
  if free:
   assert a['trick']==prev+1 and a['cards']
   lead.append((b%2,i,b));last=None;prev=a['trick']
  assert not used.intersection(a['cards']);used.update(a['cards'])
  other=min([n[t] for t in (1,3) if n[t]] or [99])
  w=dict(**key,idx=i,trick=prev,who=rel[b],free=free,before=n.copy(),last=('领' if not last else rel[seat(last)]+' '+card(last)),lastidx=last['idx'] if last else None,actual=card(a),combo=a.get('combo_type',0),wire=a['cards'],threat=other,prehead=firstout is None,me=n[0],mate=n[2],size=len(a['cards']),bomb=isbomb(a))
  if b==0:
   d=D[z];te=tt[z];au=auto[z];z+=1
   assert d['trick']==te['trick']==prev and n[0]==len(hand)==d['hand_size']==te['hand_size'] and d['is_free_lead']==free,(gid,i,d)
   assert au['state_version']==d['state_version']==te['state_version'] and d['model_id']==te['model_id']==mid
   assert sorted(d['top1_cards'])==sorted(a['cards']) and sorted(d['top1_labels'])==sorted(a['labels']) and sorted(te['top1_labels'].split())==sorted(a['labels']),(gid,i,te['top1_labels'])
   assert d['autoplay_action']==te['autoplay_action']==a['kind']==au['kind'] and au['ok'] and te['advice_status']=='ready'
   cs=d['candidates'];hv=list(hand.values());left=sub(hv,a['labels'])
   rk=' A 2 3 4 5 6 7 8 9 10 J Q K'.split()[level-1]
   def counts(cards):return C(x[1:] for x in cards if not x.startswith('JOKER'))
   cc=counts(hv);rr=counts(left)
   w.update(turn=z,version=d['state_version'],telemetry_id=te['id'],ms=te['elapsed_ms'],hand=fmt(hv),after_hand=fmt(left) if left else '空',kind=d['top1_kind'],gap=d.get('top1_top2_gap'),over_mate=bool(last and seat(last)==2 and a['cards']),on_mate=bool(last and seat(last)==2),split4=[k for k in cc if cc[k]>=4 and 0<rr[k]<4],split23=[k for k in cc if cc[k] in (2,3) and 0<rr[k]<cc[k]],low_single=sum(rr[k]==1 and k in '2345678' and k!=rk for k in rr),singles=sum(v==1 for v in rr.values()),special=[x for x in a['labels'] if x.startswith('JOKER') or x[1:]==rk],wild=a['labels'].count('H'+rk),level=rk,auto=au['ok'],status=te['advice_status'])
   for k,c in enumerate(cs):
    assert sorted(hand[x] for x in c['cards'])==sorted(c['labels'])
    w['top'+str(k+1)]=card(c);w['logit'+str(k+1)]=c['score']
   if len(hv)<=10:
    def plan(labels):return solve(labels,level) if labels else []
    base=plan(hv);w.update(opt=len(base),partition=base)
    res=[]
    for c in cs:
     rem=sub(hv,c['labels']);pl=plan(rem)
     res.append([card(c),int(bool(c['cards']))+len(pl),pl])
    w.update(choices=res,cost=res[0][1],extra=res[0][1]-len(base),better=[s[0] for s in res if s[1]<res[0][1] and s[0]!='过'])
   for x in a['cards']:del hand[x]
  n[b]-=len(a['cards']);assert n[b]>=0
  if not n[b] and a['cards']:
   finish.append(a['player'])
   if firstout is None:firstout=i
  w['after']=n.copy()
  if a['cards']:last=a
  if isbomb(a):
   nxt=next((y for y in A[i+1:] if y['trick']==prev and y['cards']),None)
   following=next((y for y in A[i+1:] if y['trick']!=prev),None)
   assert not nxt or isbomb(nxt)
   bs.append(dict(**key,idx=i,trick=prev,who=rel[b],cards=card(a),phase=['早','中','晚'][min(2,i*3//len(A))],kind='同花顺' if a['combo_type']==9 else str(len(a['cards'])),counter=rel[seat(nxt)] if nxt else '',next_idx=nxt['idx'] if nxt else None,top=not nxt,next_team=bool(following and seat(following)%2==b%2),next_self=bool(following and seat(following)==b),next_exists=bool(following),finished=n[b]==0))
  rows.append(w)
 assert all(p['settlement']['finish_ranks'][v]==i+1 for i,v in enumerate(finish))
 assert len(bs)==sum(p['bombs_by_seat']),(gid,len(bs),p['bombs_by_seat'])
 cum+=r['net_bean_delta'];peak=max(cum,peak)
 ll=[x[0] for x in lead];own=[x for x in rows if x['who']=='我']
 r.update(cum=cum,drawdown=peak-cum,headidx=firstout,head_counts=rows[firstout]['after'],lead_count=len(ll),lead_seq=''.join(rel[x[2]] for x in lead),first_control=1-ll[1],first_our_lead=next((i for i,v in enumerate(ll) if not v),None),our_pre=sum(x[0]==0 and x[1]<=firstout for x in lead),total_pre=sum(x[1]<=firstout for x in lead),opp_run=run(ll,1),our_leads=ll.count(0),lost=sum(a==0 and b==1 for a,b in zip(ll,ll[1:])),defended=sum(a==b==0 for a,b in zip(ll,ll[1:])),myplays=sum(x['size']>0 for x in own),turns=z,mybombs=sum(x['bomb'] for x in own),firstbomb=next((b['idx'] for b in bs if b['who']=='我'),None),team_bomb_lost=sum(x['who'] in '我友' and x['counter'] in ('左','右') for x in bs),end_counts=n,close_pre=any(x['prehead'] and any(u in (1,2) for u in x['before'][::2]) for x in rows),lead_cards=sum(x['size'] for x in rows if x['free'] and x['who'] in '我友'))
 acts+=rows;bombs+=bs
save('ledger',now);save('actions',acts);save('bombs',bombs);save('timeline',timeline)
print('aligned',len(acts),len(bombs),len(logacts),len(timeline))



# Student quantiles from the exact density after x=sqrt(df)*tan(theta).
from functools import lru_cache
@lru_cache(None)
def critical(df):
 def integ(x):
  v=[x,math.sin(x)]
  for j in range(2,df):v.append((math.sin(x)*math.cos(x)**(j-1)+(j-1)*v[-2])/j)
  return v[df-1]
 lo=0;hi=math.pi/2;target=.95*integ(hi)
 for i in range(55):
  x=(lo+hi)/2
  if integ(x)<target:lo=x
  else:hi=x
 return math.sqrt(df)*math.tan(x)
assert abs(critical(20)-2.085963)<1e-5
def stats(x):
 n=len(x);v=avg(x)
 if n<2:return v,None,None,None,None
 sd=st.stdev(x);se=sd/math.sqrt(n);w=critical(n-1)*se
 return v,sd,se,v-w,v+w
def wilson(p,n):
 z=1.959964;d=1+z*z/n;u=(p+z*z/(2*n))/d;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return max(0,u-w),min(1,u+w)
groups=[];results=['# 数表 · 单排 21 局与中级场历史','', '胜率附 Wilson 95% 区间。其他区间为逐局独立假设下均值 t 区间，仅供描述。表中双上、双下、自加、敌加均为组内百分数，敌加指至少一名对手加倍。SM 为本人实际暴露倍数。缺分不计入牌分均值。n=1 不估方差，空组无估计。精确值、各分项、标准差、标准误、区间、风险、分组 ID 见 groups.csv。']
def section(title):
 results.extend(['','## '+title,'','|分组|n|胜率% [95%]|开局|双上%|双下%|E[G]|S|M|SM|自加%|敌加%|净豆|场均|场均95%|','|---|'+'---:|'*14])
def group(label,x):
 n=len(x);r=dict(group=label,n=n,ids=' '.join(str(a['id']) for a in x));groups.append(r)
 if not n:
  results.append('|'+label+'|0|'+'—|'*13);return
 f=lambda k:[i[k] for i in x if i[k]!=None]
 p=avg(f('won'));lo,hi=wilson(p,n)
 r.update(sessions=len(set(f('session_id'))),wins=sum(f('won')),wr=p,wlow=lo,whigh=hi,up=f('G').count(4)/n,down=f('G').count(-4)/n,score_n=len(f('opening_strength')),score=avg(f('opening_strength')) if f('opening_strength') else None,selfrate=avg([i>1 for i in f('S')]),opprate=avg(f('opp')),maxdd=risk(x)[0],peak=risk(x)[1],trough=risk(x)[2],winning=run(f('won'),1),losing=run(f('won'),0),grossplus=sum(i for i in f('net_bean_delta') if i>0),grossminus=sum(i for i in f('net_bean_delta') if i<0))
 for k in ['G','net_bean_delta','base','op','own','fee','R','units','S','M','SM','T']:
  r[k+'_sum']=sum(f(k))
  for t,v in zip(['','_sd','_se','_lo','_hi'],stats(f(k))):r[k+t]=v
 r['covMG']=r['op']/4000-(r['M']-1)*r['G']
 k='net_bean_delta';ci=f"{r[k+'_lo']:.0f}…{r[k+'_hi']:.0f}" if n>1 else '—'
 score=f"{r['score']:.2f}" if r['score'] else '—'
 results.append(f"|{label}|{n}|{p*100:.1f} [{100*lo:.1f},{100*hi:.1f}]|{score}|{100*r['up']:.1f}|{100*r['down']:.1f}|{r['G']:+.3f}|{r['S']:.2f}|{r['M']:.2f}|{r['SM']:.2f}|{100*r['selfrate']:.1f}|{100*r['opprate']:.1f}|{r[k+'_sum']:+}|{r[k]:+.0f}|{ci}|")
def select(label,fn,x=now):group(label,[a for a in x if fn(a)])
section('主分析与执行敏感性')
group('本机',now)
select('无局内异常',lambda a:not (a['autoplay_pauses'] or a['my_hosted_actions'] or a['deferred_turns']))
group('全部动作一致',now) # asserted before reporting
group('另去掉局后超时关联局',now[:-1])
section('首出与对手加倍')
for pos,ch in zip(('self','left','partner','right'),rel):select(ch+'首出',lambda a:a['first_seat_rel']==pos)
def front(x,prefix):
 for i,name in [(1,'我方'),(0,'对方')]:
  z=[a for a in x if a['front']==i];group(prefix+name+'先',z)
  for j,h in enumerate(['敌不加','敌加']):select(prefix+name+'先 '+h,lambda a:a['opp']==j,z)
front(now,'')
section('开局分层 · 左闭右开')
for v in ['<3','3–5','5–7.3','≥7.3']:
 z=[a for a in now if a['strength']==v];group(v,z)
 for j,h in enumerate(['对先','我先']):select(v+h,lambda a:a['front']==j,z)
section('倍率 · 对手按最高档互斥，另列交叉')
for k,name in [('S','本人'),('T','队友'),('max','敌最高'),('leader_mult','首出者')]:
 for i in [1,2,4]:select(name+str(i),lambda a:(max(a['L'],a['H']) if k=='max' else a[k])==i)
for label,func in [('任一敌2',lambda a:2 in (a['L'],a['H'])),('双敌加',lambda a:a['both']),('自敌同加',lambda a:a['S']>1 and a['opp']),('首出者加',lambda a:a['leader_mult']>1),('敌加且敌领者加',lambda a:not a['front'] and a['leader_mult']>1),('高暴露SM≥2',lambda a:a['SM']>=2),('SM<2',lambda a:a['SM']<2),('敌加',lambda a:a['opp']),('敌不加',lambda a:not a['opp']),('双下',lambda a:a['G']==-4),('双上',lambda a:a['G']==4),('首墩我控',lambda a:a['first_control']),('首墩敌控',lambda a:not a['first_control']),('胜局',lambda a:a['won']),('败局',lambda a:not a['won'])]:select(label,func)
for v in [-4,-2,-1,1,2,4]:select('G='+str(v),lambda a:a['G']==v)
section('时间及尾部敏感性')
for h,y in [('前20',now[:20]),('后20',now[-20:]),('1–7',now[:7]),('8–14',now[7:14]),('15–21',now[14:]),('去最大赢', [i for i in now if i['id']!=1747]),('去最大亏',[i for i in now if i['id']!=1749]),('去两端各1',[i for i in now if i['id'] not in (1747,1749)]),('最大五亏',sorted(sorted(now,key=lambda i:i['net_bean_delta'])[:5],key=lambda i:i['id']))]:group(h,y)
section('历史 · 排队方式不明，不与本机同口径推断')
old=[i for i in allrows if i not in now]
group('同SHA此前',[r for r in old if r['model_sha256']==ex['onnx_sha256']])
group('同SHA合并',now);group('历史全部',old);group('全版本合并',allrows)
for h in dict.fromkeys(r['model_sha256'] for r in allrows):
 x=[r for r in allrows if r['model_sha256']==h];v=h[:8]
 group(v,x);select(v+' selective',lambda a:a['double_mode']=='selective_2x',x)
 front(x,v+' ')
 for name,fn in [('弱',lambda a:a['strength']=='<3'),('强',lambda a:a['strength']=='≥7.3'),('高倍',lambda a:a['SM']>=2)]:select(v+name,fn,x)
save('groups',groups)
(O/'TABLES.md').write_text('\n'.join(results)+'\n',encoding='utf8')
print(groups[0])
for g in [0,1]:
 xx=[x for x in now if x['won']==g]
 print('胜',g,len(xx),[(k,sum(x[k] for x in xx)) for k in ['turns','myplays','first_control','our_pre','total_pre','opp_run','our_leads','lost','defended','lead_cards','mybombs','total_tricks','lead_count','server_duration_s','first_our_lead']])
print('joint',C((x['my_rank'],x['partner_rank']) for x in now))
u=[r for r in acts if r['who']=='我']
print('time',np.percentile([r['ms'] for r in u],[50,95,99,100]),'gaps',sum(r['gap']!=None for r in u))
for y in ['G','net_bean_delta']:
 v=np.array([x[y] for x in now]);o=np.array([x['opening_strength'] for x in now]);print(y,'corr',np.corrcoef(v,o)[0,1])
 for k in [3,5,7]:
  idx=np.random.default_rng(20261214).integers(0,21,(20000,math.ceil(21/k),1))
  b=((idx+np.arange(k))%21).reshape(20000,-1)[:,:21]
  print('circular',k,np.percentile(v[b].mean(1),[2.5,97.5]))
print('auc',avg([float(x['opening_strength']>y['opening_strength'])+.5*(x['opening_strength']==y['opening_strength']) for x in now for y in now if x['won'] and not y['won']]))
print('strength adjusted',[(v,[(len(z),avg([a['G'] for a in z]),avg([a['net_bean_delta'] for a in z])) if z else None for z in [[x for x in now if x['strength']==v and x['front']==i] for i in (1,0)]]) for v in ['<3','3–5','5–7.3']])


# Only the public prefix and our own hand enter this combinatorial stress test.
def exposure(initial,prefix,m):
 deck=([s+v for s in "SHCD" for v in "A 2 3 4 5 6 7 8 9 10 J Q K".split()]+['JOKER_BIG','JOKER_SMALL'])*2
 un=sub(deck,initial)
 for a in prefix:
  if a['player']!=m:un=sub(un,a['labels'])
 assert len(un)==33
 cc=C(x if x.startswith('JOKER') or x=='H2' else x[1:] for x in un)
 high=['H2','2','Q','K','A','JOKER_SMALL','JOKER_BIG']
 other=len(un)-sum(cc[k] for k in high)
 print('unseen',cc)
 for n in (20,2):
  total=math.comb(33,n);cnt=[0,0]
  for draw in itertools.product(*(range(cc[k]+1) for k in high)):
   if not 0<=n-sum(draw)<=other:continue
   ways=math.comb(other,n-sum(draw))*math.prod(math.comb(cc[k],v) for k,v in zip(high,draw))
   if sum(draw[-2:]):cnt[0]+=ways
   if max(draw[1:5])+draw[0]>=2 or max(draw[-2:])>=2:cnt[1]+=ways
  print('seat size',n,cnt,total,np.array(cnt)/total)
r17=replays[1749]
exposure(r17['my_initial_hand_labels'],r17['actions'][:48],r17['my_seat'])
# Prefix summaries, excluding concealed state.
for pos in rel:
 z=[b for b in bombs if b['who']==pos]
 first=list({b['id']:b['idx'] for b in reversed(z)}.values())
 print(pos,len(z),len(first),st.median(first),C(x['phase'] for x in z),sum(x['top'] for x in z),sum(x['next_exists'] for x in z),sum(x['next_self'] for x in z),sum(x['next_team'] for x in z))
print('special by cards remaining')
for n in [0,1,2]:
 z=[c for x in u if (0 if x['me']>18 else 1 if x['me']>10 else 2)==n for c in [('配' if c=='H'+x['level'] else '级') if not c.startswith('JOKER') else c for c in x['special']]]
 print(n,C(z))
print('explore timing')
for w in [0,1]:
 subset=[x for x in now if x['won']==w]
 act=[i for i in acts if i['id'] in [x['id'] for x in subset]]
 print(w,'prehead opp streaks', [run([int(c in '左右') for c in x['lead_seq'][:x['total_pre']]],1) for x in subset])
 print('mate near',sum(i['who']=='我' and i['mate'] in (1,2) for i in act))
print('wire',C(x['kind'] for x in u if x['split4']),C(x['kind'] for x in u if x['on_mate']))
print('table',[(r['game_id'],r['max_risk_beans']) for r in now if r['bankrupt']])
print('storage',q('select count(distinct session_id) from matches where room_tag="classic_middle" and id<=1757').fetchone()[0])

# Additional checks when evaluating the other report
section('补充交叉及历史核对')
for title,x in [('此前',old),('全部',allrows)]:
 for flag in [1,0]:group(title+'敌加'+str(flag),[r for r in x if r['opp']==flag])
for v in [5,6]:
 select(('[5,6)' if v==5 else '[6,7.3)'),lambda a:v<=a['score']<(6 if v==5 else 7.3))
for v in [0,1]:
 select('头游前敌连续领≥4 '+str(v),lambda a:int(run([int(c in '左右') for c in a['lead_seq'][:a['total_pre']]],1)>=4)==v)
for i in [1,0]:select('同公式历史先手标记'+str(i),lambda a:a['front']==i and 'formula_a_v2' in a['strategy_snapshot'],old)
save('groups',groups)
(O/'TABLES.md').write_text('\n'.join(results)+'\n',encoding='utf8')
natural=[]
for r in now:
 ranks="A 2 3 4 5 6 7 8 9 10 J Q K A".split()
 h=[x for x in replays[r['id']]['my_initial_hand_labels'] if x!='H'+ranks[int(r['level'])-1]]
 seq=[s+ranks[i]+'-'+ranks[i+4] for s in 'SHDC' for i in range(10) if all(s+v in h for v in ranks[i:i+5])]
 natural.append(dict(id=r['id'],same4=[v for v,c in C(x[1:] for x in h if '_' not in x).items() if c>=4],windows=seq,wild=r['n_wild']))
save('natural',natural)
print('raw bomb groups, windows, wild',*[sum(len(x[k]) for x in natural) for k in ['same4','windows']],sum(x['wild'] for x in natural))
print('sample',[(x['group'],x['n'],x.get('G'),x.get('net_bean_delta_sum')) for x in groups[-10:]])
assert q('select count(*) from turn_telemetry where session_id=? and id<=35455',(sid,)).fetchone()[0]==437
for r in snap:
 x=q('select game_id from turn_telemetry where session_id=? and state_version=? and substr(recorded_at,1,19)=?',(sid,r['version'],r['timeUTC'][:19].replace(' ','T'))).fetchall()
 assert len(x)==1 and x[0][0]=='game-0021'
assert len(logacts)==437 and all(i['ok'] for i in logacts)
# Static review of the published threshold sensitivity; no optimization.
for t in [7.3,6.5,6,5.8,5.5,5]:
 z=[int(i['M']*i['G']*4000) for i in now if i['score']>=t]
 print(t,len(z),sum(z),sum(min(70000,max(-70000,2*j))-j for j in z))
print('distinct game histories',len(set(x['session_id'] for x in old)))

notes=[
(12,[74,82],'A · 唯一可证的保三机会','右家第一、队友第二。idx 74 左家已经打出 C6，整副牌扣掉公开前缀与本人牌，左只剩 99、QQ、AA、小王。过后对方无一手清台，保留级 J、红桃同花顺及三带二组合路线，可以保证第三。出 CJ 后对方有强制获胜策略，直至 idx 82 已无解。验证见 duel.py 与 verify.py 两套搜索。名次差一档，正常结算差 4,000。'),
(19,[83,85],'A 排除归责 · D 结果偏见','idx 85 扣牌后只余 H5 H7 H8 H9 HJ，J 是级，配 6 即同花顺，能一次压过五 Q。过也让对方自由领完。12 种合法应答含过，零种能保证第三。拆 Q 会增大静态手数，但把本局 4,000 归因于拆 Q 不成立。以此作求解器阴性对照。'),
(17,[16,44,48],'最大亏损 · C','idx 16 四炸被左反压。idx 44 六 Q 抢回，idx 48 余级 2 和 JJ。出级 2 或 JJ 都是两手，左只剩两张，先出对子给了潜在直接走完的机会。实际右以大王接走，左在 idx 59 出完。比较两路线需按公开历史抽样，不得固定右有王。'),
(21,[8,64,66,69,72,75,78],'第二大亏损 · B 延迟夺权，A 局外暂停','idx 8 拆 Q 打三带二。右头游后自己手握五张 4 与 5、8 两单，idx 64 可炸大王。左从 9 张连续打到 5 张，自己到 idx 75 才夺回。早炸也要处理两单，不能保证保二。配对比较 64、66、69、72 与延迟炸。暂停发生在结算后，和本局出牌分开。'),
(15,[38,54,68,71,74],'第三大亏损 · B 高分双下、两炸失控','三个天然四炸，idx 38 和 54 各被反压，队友 idx 8 也被压。idx 68 和 71 可用十炸，友余三，压住对方可能给队友接牌，也可能阻断队友接管。实际友 idx 73 接对后余一。对三种队友响应策略测保二率。高分 6.90 未达 7.30。'),
(2,[0,32,36,56],'第四大亏损 · B 拆组合','首攻对 3 与三连对均有候选。idx 32 普通顺子抽掉 S10 和 C9，损失自然十炸和梅花顺的完整性。两种原组合共享 C10，不能当成两套独立控制资源。idx 36 仍有配牌补梅花顺，比较当下用配和留后。与同为 5.90 且本人先的第 5 局对照。'),
(20,[54,68,74,77],'第五大亏损 · B 正向止损','左家已清空，过后五 K 与梅花同花顺可分开用，最终本人第二，实际比双下档少亏 20,000。仅是档位差。应比较 idx 54 用配凑六炸与保留两套控制，不把本次结果当作唯一正确打法。'),
(3,[57,61,63,66,69],'B · 无倍率双下','右已在 idx 58 走头游。idx 61 补梅花最高同花顺可争接风，改变不了已产生的第一名。idx 63 拆 Q 后仍能组同花顺，idx 66 左余七可截四炸。要模拟夺回后剩四张及队友接手，不能从最终左有大顺倒推早炸必胜。'),
(13,[59,63,67],'B · 友余两张未赢','四个 9 换来领出，idx 63 出单 2，比出对 2 多一手，静态从 4 到 5。队友当时三张，出单也可能有送牌价值，idx 65 友出大王余二，右 idx 68 炸完。优先比较出对与送单后的团队名次。'),
(10,[48,80,91],'C · 弱牌队友余一','本人四炸遭反压。idx 80 对 KK 只有过，左 idx 83 头游，过后争三阶段亦无可强制获胜的选择。应把反事实前移至 48，不能仅凭友剩一张就定性。'),
(8,[46,50,72],'A 手数差 · 双上对照','idx 50 出 88 后静态至少两手，Top5 三带二可留 AA 加红桃配成三张，总手数从 3 降至 2。但保留十炸有控牌价值，实际双上。用作禁止一律最少手数的回归案例。'),
(5,[0,12,64,68],'双上 · 与第 2 局同开局分','两局同为本人首出和 5.90，本局无敌加。早炸被反压后，idx 64 再夺权，68 领三带二，队友接管后走头游。比较两局相同评分下对方压力及手牌连贯性，不能将差异全归倍率。'),
(16,[31,35,57],'对手先且加倍唯一局 · 双上','右先并 2 倍。四张 10 炸夺权后领三带二，友先走，保留五张 3 直接接完。与第 15 局对照，测试保留能清空的整炸，禁止从单局估先手交互。'),
(6,[15,47],'相对低分的正例 · C','4.55 属中段。早炸被反压仍由我方续领。idx 47 在友单 J 上接 A 后保留五炸，本人头游。仅作较低分双上参考，不能充作小于 3 的弱牌翻盘。'),
(9,[42,46,64],'B · 级牌拆分','idx 42 用两张级牌跟 K 对，拆散含配的四张级牌。改打十炸在自由出完假设下更短，实际 idx 46 十炸仍被反压。测试提前炸的胜负差，不把静态成本直接当 EV。'),
(1,[45,89],'配合与拆级牌对照','idx 45 拆级牌对跟十对，保留配牌，最终队友第一本人第二。用完整对照检验拆级牌是否一律应罚。'),
(4,[38,62],'应对限制 · 双上','idx 62 仅有五张完整三带二，当前必须跟对或过。接对 K 会增加静态手数，仍拿到头游。以真实跟牌约束测试静态筛选。'),
(7,[42,76],'反压仍双上','五炸仍被右家反压，队友随后连续领出。以团队后续控牌与个人是否被压分开验证。'),
(11,[37,53],'高分双上','idx 37 用顺子接友顺子，后续以配牌组五炸收尾。需比较过牌分支，双上也不能证明压友正确。'),
(14,[48,68],'反压后头游','四 A 和同花顺存在取舍，四 A 被反压但我方赢得下轮领出。比较对手二次反压与末手大王的共同价值。'),
(18,[53,83],'低中分失利','idx 53 以级牌跟 K，尚可过牌。idx 83 仅两人争三，对方尚有反击组合，求解无必胜。比较早期交权，避免末手归责。')]
cases=['# 21 局关键动作与证据','', '顺序按问题优先。四家均按我、左、友、右。倍率为结算值，不假定加倍时已见。idx、墩均从 0 起。领表示自由出牌。候选后数字为原始分数，非概率。A 代表可证的具体命题，B 为优先审计，C 需模拟，D 指基于结局的偏见。所有其余动作、原始牌 ID、Top4/5、决策版本和出牌后本人牌见 actions.csv。','', '本批没有对方先且加倍的败局、评分 ≥7.30 的牌、评分 <3 的胜局或局内明确执行故障，故不以邻近类别冒充。']
assert sorted(i[0] for i in notes)==list(range(1,22))
for num,steps,label,comment in notes:
 r=now[num-1]
 cases+=['',f"## {r['game_id']} · DB {r['id']} · {label}",'',f"开局 {r['score']:.2f}，级 {r['level']}，{r['first_seat_rel']} 先。倍率 {r['S']}/{r['L']}/{r['T']}/{r['H']}，我/友第 {r['my_rank']}/{r['partner_rank']}，净 {r['net_bean_delta']:+}。",'',comment,'','|idx / 墩|行动前 → 后|本人手牌|桌面|Top1 / 2 / 3|分差|执行|','|---|---|---|---|---|---|---|']
 for i in steps:
  t=next(x for x in u if x['id']==r['id'] and x['idx']==i)
  opts=' / '.join(t['top'+str(j)]+' ('+str(round(t['logit'+str(j)],3))+')' for j in range(1,4) if 'top'+str(j) in t)
  cases.append(f"|{i} / {t['trick']}|{t['before']} → {t['after']}|{t['hand']}|{t['last']}|{opts}|{t['gap'] if t['gap'] is not None else '—'}|{t['actual']}|")
(O/'CASES.md').write_text('\n'.join(cases)+'\n',encoding='utf8')


