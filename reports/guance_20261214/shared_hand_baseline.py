"""Closed simulator only. Bounds on rank changes after first place is fixed."""
from pathlib import Path
from collections import Counter
from math import comb,log2
import csv,statistics
O=Path(__file__).resolve().parent
f=O.parent/'guance_v51_middle_independent_20261214/exp_bomb_620m/out_formal_620000000_2000/games.csv'
with f.open(encoding='utf-8-sig') as s:
 rows=[r for r in csv.DictReader(s) if r['arm']=='baseline' and r['env']=='dual_v46']
assert len(rows)==4000
assert {(int(r['seed']),int(r['shift'])) for r in rows}=={(620000000+d,k) for d in range(2000) for k in (0,1)}
hist=Counter()
for r in rows:
 a=list(map(int,r['finish_order'].split('-')))
 assert sorted(a)==list(range(4))
 rank=a.index(a[0]^2)
 g=[0,4,2,1][rank]*(1 if a[0]%2==0 else -1)
 assert g==int(r['g'])
 hist[g]+=1
n=len(rows)
print('G histogram',sorted(hist.items()),'mean',sum(g*v for g,v in hist.items())/n)
win=sum(hist[g] for g in [1,2,4]);loss=n-win
print('team first',win,'opponent first',loss)
print('opp first, our 2nd',loss-hist[-4],(loss-hist[-4])/loss,'DL',hist[-4]/loss)
print('our first, DW',hist[4]/win)
for label,delta in [('best possible after enemy first',3*hist[-4]+hist[-2]),('best possible after own first',3*hist[1]+2*hist[2])]:
 print(label,delta/n)
x=comb(81,27)*comb(54,27); y=comb(54,27)
print('labeled deals',x,y,log2(x),log2(y))

