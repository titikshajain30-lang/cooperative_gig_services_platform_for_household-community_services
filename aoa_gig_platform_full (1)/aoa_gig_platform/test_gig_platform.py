import itertools, random, json
from gig_platform import *
res=[]
def t(name,action,expected,fn):
    try: ok=bool(fn())
    except Exception as e: ok=False
    res.append((name,action,expected,"Pass" if ok else "Fail"))
def bf(a):
    n,m=len(a),len(a[0]); return min(sum(a[i][p[i]] for i in range(n)) for p in itertools.permutations(range(m),n))
def sched_bf(jobs):
    best=0
    for r in range(len(jobs)+1):
        for sub in itertools.combinations(jobs,r):
            if all(x[1]<=y[0] or y[1]<=x[0] for x,y in itertools.combinations(sub,2)): best=max(best,sum(j[2] for j in sub))
    return best
rr=random.Random(5)
sq=[[[rr.randint(1,50) for _ in range(5)] for _ in range(5)] for _ in range(200)]
t("Empty job list","Plan a day with no jobs","Total pay 0, no jobs chosen",lambda: best_schedule([])==(0,[]))
t("Hungarian vs brute force","200 random 5 x 5 cost matrices","Same minimum cost as brute force",lambda: all(hungarian(a)[1]==bf(a) for a in sq))
t("Greedy counter-example","Matrix [[1,2],[2,100]]","Greedy 101, Hungarian 4",lambda: greedy_matching([[1,2],[2,100]])[1]==101 and hungarian([[1,2],[2,100]])[1]==4)
t("More workers than jobs","3 jobs, 5 workers","Distinct workers; cost equals brute force",lambda: (lambda a:(len(set(hungarian(a)[0]))==3 and hungarian(a)[1]==bf(a)))([[rr.randint(1,30) for _ in range(5)] for _ in range(3)]))
g={'A':[('B',1),('C',4)],'B':[('A',1),('C',2)],'C':[('A',4),('B',2)]}
t("Dijkstra known graph","Shortest paths from A","A 0, B 1, C 3",lambda: dijkstra(g,'A')=={'A':0,'B':1,'C':3})
t("Unreachable node","Add isolated node D","Distance of D is infinity",lambda: dijkstra({**g,'D':[]},'A')['D']==float('inf'))
P=[(round(rr.random()*5,2),i) for i in range(500)]
t("Top-K correctness","k = 10 of 500 providers","Equals first 10 of full sort",lambda: top_k_providers(P,10)==sorted(P,reverse=True)[:10])
t("Top-K with small pool","k = 5 with only 3 providers","All 3 returned, sorted",lambda: top_k_providers([(3,'a'),(5,'b'),(4,'c')],5)==[(5,'b'),(4,'c'),(3,'a')])
js=[[(s:=rr.randint(0,10),s+rr.randint(1,5),rr.randint(1,100)) for _ in range(rr.randint(1,8))] for _ in range(200)]
t("Day planner vs brute force","200 random job sets","Same maximum pay as brute force",lambda: all(best_schedule(j)[0]==sched_bf(j) for j in js))
t("No overlap in chosen jobs","Check 200 plans","Chosen jobs never overlap, pay adds up",lambda: all((lambda r:(sum(x[2] for x in r[1])==r[0] and all(x[1]<=y[0] for x,y in zip(r[1],r[1][1:]))))(best_schedule(j)) for j in js))
t("Profit share balance","Surplus 10000, points 40/25/35","Payouts 4000/2500/3500, sum 10000",lambda: share_profit(10000,{'a':40,'b':25,'c':35})=={'a':4000.0,'b':2500.0,'c':3500.0})
for i,r in enumerate(res,1): print(i,r)
