"""Fixed-outcome decomposition of the 610M diagnostic. No policy or simulator imports."""
from pathlib import Path
import csv,math,collections,statistics as st
O=Path(__file__).resolve().parent
D=O.parent/'guance_v51_middle_independent_20261214/diag_610m/out_formal_610000000_2000'
def load(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def ci(x):
 m=st.mean(x);h=1.96*st.stdev(x)/math.sqrt(len(x))
 return [round(v,5) for v in (m,m-h,m+h)]
def grouped(z):
 return {k:[st.mean(x[k] for x in z[i:i+4]) for i in range(0,len(z),4)] for k in z[0]}
G=load(D/'games.csv');assert len(G)==32000
rows=[];P={}
for p in ['hco_avg','v46']:
 for h in ['a100','v51']:
  x=sorted([r for r in G if r['partner']==p and r['hero']==h],key=lambda r:(int(r['deal_idx']),int(r['shift'])))
  assert len(x)==8000
  obs=[]
  for i,r in enumerate(x):
   assert (int(r['deal_idx']),int(r['shift']))==divmod(i,4)
   g=int(r['g']);s=float(r['s_mult']);m=float(r['m_mult'])
   l,v=[float(r[k]) for k in ('left_os','right_os')]
   ms=(2+int(l>=7.3)+int(v>=7.3))/2
   sym=s*ms*g-.15;net=s*m*g-.15
   assert abs(sym-float(r['net_sym2x']))<1e-6 and abs(net-float(r['net_uncapped']))<1e-6
   obs.append(dict(G=g,fee=-.15,no_double=g-.15,opponent=(m-1)*g,self=(s-1)*m*g,sym=sym,stress=net,stress_minus_sym=net-sym,cap=float(r['net_capped']),dl=int(g==-4),high_dl=int(s*m>=2 and g==-4),high_dl_cost=net*int(s*m>=2 and g==-4)))
  P[p,h]=grouped(obs)
 for h in ['a100','v51','difference']:
  z=P[p,h] if h!='difference' else {k:[i-j for i,j in zip(P[p,'v51'][k],P[p,'a100'][k])] for k in P[p,'v51']}
  print(p,h)
  for k,v in z.items():
   a,b,c=ci(v)
   print(k,a,b,c)
   rows.append(dict(partner=p,hero=h,metric=k,deals=len(v),mean=a,low=b,high=c))
with (O/'economy_gap.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
R=load(O/'middle.csv')
for r in (R,R[-21:]):
 print('live',len(r),sum(float(x['M'])>1 for x in r),sum(float(x['SM'])>=2 and int(x['G'])==-4 for x in r),sum(int(x['net_bean_delta']) for x in r if float(x['SM'])>=2 and int(x['G'])==-4))

