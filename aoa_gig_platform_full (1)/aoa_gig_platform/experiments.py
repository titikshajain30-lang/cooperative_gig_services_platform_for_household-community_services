import random, time, json, heapq, itertools, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gig_platform import *

plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
C=["#6366f1","#0ea5e9","#10b981","#f59e0b","#ef4444","#a855f7"]
R={}
SK=["Plumber","Electrician","Cleaner","Tutor","Cook"]
def gen(n,m,seed):
    r=random.Random(seed)
    W=[dict(skill=r.choice(SK),x=r.randint(0,10),y=r.randint(0,10),rate=r.randint(200,600),rating=round(3.3+r.random()*1.7,1)) for _ in range(m)]
    J=[dict(skill=r.choice(SK),x=r.randint(0,10),y=r.randint(0,10)) for _ in range(n)]
    return J,W
def cost(J,W): return [[math.hypot(j['x']-w['x'],j['y']-w['y'])+w['rate']/20+(0 if j['skill']==w['skill'] else 50) for w in W] for j in J]
def save(name): plt.tight_layout(); plt.savefig(name,dpi=200); plt.close()

# V1 composition
J,W=gen(12,40,42)
bands=[("Below 4.0",lambda r:r<4.0),("4.0 to 4.4",lambda r:4.0<=r<4.5),("4.5 and above",lambda r:r>=4.5)]
cnt={b:[sum(1 for w in W if w['skill']==s and f(w['rating'])) for s in SK] for b,f in bands}
R['v1']={b:cnt[b] for b in cnt}
fig,ax=plt.subplots(figsize=(6.4,3)); bot=np.zeros(5)
for (b,_),col in zip(bands,["#c7d2fe","#818cf8","#4338ca"]):
    ax.bar(SK,cnt[b],bottom=bot,label="Rating "+b,color=col); bot+=np.array(cnt[b])
ax.set_ylabel("Number of workers"); ax.set_title("Worker pool by service and rating band (40 workers, seed 42)"); ax.legend(frameon=False,fontsize=7); save("fig41.png")

# V2 cost greedy vs hungarian
ns=[10,20,40,80,160]; g_m=[];h_m=[]
for n in ns:
    gs=[];hs=[]
    for s in range(20):
        J,W=gen(n,n,s); c=cost(J,W)
        gs.append(greedy_matching(c)[1]); hs.append(hungarian(c)[1])
    g_m.append(np.mean(gs)); h_m.append(np.mean(hs))
R['v2']=dict(n=ns,greedy=g_m,hung=h_m)
x=np.arange(len(ns)); fig,ax=plt.subplots(figsize=(6.4,3))
ax.bar(x-.2,g_m,.4,label="Greedy matching",color="#cbd5e1"); ax.bar(x+.2,h_m,.4,label="Hungarian algorithm",color=C[0])
ax.set_xticks(x,[f"n = {n}" for n in ns]); ax.set_ylabel("Mean total cost (20 seeds)"); ax.set_title("Total assignment cost: Greedy versus Hungarian"); ax.legend(frameon=False); save("fig42.png")

# V3 time vs n
tn=[50,100,200,300,400]; tg=[];th=[]
for n in tn:
    J,W=gen(n,n,1); c=cost(J,W)
    t=time.perf_counter(); [greedy_matching(c) for _ in range(3)]; tg.append((time.perf_counter()-t)/3*1000)
    t=time.perf_counter(); [hungarian(c) for _ in range(2)]; th.append((time.perf_counter()-t)/2*1000)
R['v3']=dict(n=tn,greedy=tg,hung=th)
fig,ax=plt.subplots(figsize=(6.4,3)); ax.plot(tn,tg,"-o",color="#64748b",label="Greedy O(n\u00b7m)"); ax.plot(tn,th,"-o",color=C[5],label="Hungarian O(n\u00b2\u00b7m)")
ax.set_yscale("log"); ax.set_xlabel("Number of jobs = number of workers (n)"); ax.set_ylabel("Running time (ms, log scale)"); ax.set_title("Running time of the two matching algorithms"); ax.legend(frameon=False); save("fig43.png")

# V4 dijkstra heap vs array
def dij_array(adj,src):
    n=len(adj); dist=[float('inf')]*n; dist[src]=0; done=[False]*n
    for _ in range(n):
        u=-1;b=float('inf')
        for i in range(n):
            if not done[i] and dist[i]<b: u,b=i,dist[i]
        if u<0: break
        done[u]=True
        for v,w in adj[u]:
            if b+w<dist[v]: dist[v]=b+w
    return dist
def rgraph(V,seed):
    r=random.Random(seed); adj=[[] for _ in range(V)]
    for i in range(1,V):
        j=r.randrange(i); w=r.randint(1,20); adj[i].append((j,w)); adj[j].append((i,w))
    for _ in range(3*V):
        a,b=r.randrange(V),r.randrange(V); w=r.randint(1,20); adj[a].append((b,w)); adj[b].append((a,w))
    return adj
def dij_heap(adj,src):
    g={i:adj[i] for i in range(len(adj))}; return dijkstra(g,src)
vs=[250,500,1000,2000]; th_=[];ta=[]
dij_heap(rgraph(300,1),0); dij_array(rgraph(300,1),0)
for V in vs:
    adj=rgraph(V,V); 
    t=time.perf_counter(); d1=dij_heap(adj,0); th_.append((time.perf_counter()-t)*1000)
    t=time.perf_counter(); d2=dij_array(adj,0); ta.append((time.perf_counter()-t)*1000)
    assert all(d1[i]==d2[i] for i in range(V))
R['v4']=dict(V=vs,heap=th_,array=ta)
fig,ax=plt.subplots(figsize=(6.4,3)); ax.plot(vs,ta,"-o",color="#ef4444",label="Array scan  O(V\u00b2)"); ax.plot(vs,th_,"-o",color="#10b981",label="Binary heap  O((V+E) log V)")
ax.set_xlabel("Number of localities (V), edges E \u2248 4V"); ax.set_ylabel("Running time (ms)"); ax.set_title("Dijkstra: array scan versus binary heap"); ax.legend(frameon=False); save("fig44.png")

# V5 top-k
def topk_sort(p,k): return sorted(p,reverse=True)[:k]
ks=[10**4,5*10**4,10**5,2*10**5]; tm=[];ts=[];tl=[]
for n in ks:
    rr=random.Random(n); P=[(round(rr.random()*5,3),i) for i in range(n)]
    t=time.perf_counter(); a=top_k_providers(P,10); tm.append((time.perf_counter()-t)*1000)
    t=time.perf_counter(); b=topk_sort(P,10); ts.append((time.perf_counter()-t)*1000)
    t=time.perf_counter(); c=heapq.nlargest(10,P); tl.append((time.perf_counter()-t)*1000)
    assert a==b==c
R['v5']=dict(n=ks,heap=tm,sort=ts,nlargest=tl)
x=np.arange(len(ks)); fig,ax=plt.subplots(figsize=(6.4,3))
ax.bar(x-.27,tm,.27,label="Our min-heap loop",color=C[0]); ax.bar(x,ts,.27,label="Full sort",color="#cbd5e1"); ax.bar(x+.27,tl,.27,label="heapq.nlargest",color=C[2])
ax.set_xticks(x,[f"{n:,}" for n in ks]); ax.set_xlabel("Number of providers (k = 10)"); ax.set_ylabel("Running time (ms)"); ax.set_title("Top-K selection: three methods"); ax.legend(frameon=False); save("fig45.png")

# V6 scheduling quality
def gjobs(n,r):
    out=[]
    for _ in range(n):
        s=r.randint(0,40); out.append((s,s+r.randint(1,8),r.randint(100,600)))
    return out
def earliest(jobs):
    tot=0;last=-1
    for s,e,w in sorted(jobs,key=lambda x:x[1]):
        if s>=last: tot+=w;last=e
    return tot
def richest(jobs):
    tot=0;ch=[]
    for s,e,w in sorted(jobs,key=lambda x:-x[2]):
        if all(e<=a or b<=s for a,b,_ in ch): ch.append((s,e,w));tot+=w
    return tot
r=random.Random(7); od=[];ge=[];gr=[]
for _ in range(300):
    J=gjobs(25,r); o=best_schedule(J)[0]; od.append(o); ge.append(earliest(J)); gr.append(richest(J))
pe=100*np.mean(ge)/np.mean(od); pr=100*np.mean(gr)/np.mean(od)
R['v6']=dict(dp=float(np.mean(od)),earliest=float(np.mean(ge)),richest=float(np.mean(gr)),pe=pe,pr=pr)
fig,ax=plt.subplots(figsize=(6.4,3)); lab=["Greedy: earliest finish","Greedy: highest pay","Dynamic programming"]; val=[np.mean(ge),np.mean(gr),np.mean(od)]
ax.bar(lab,val,color=["#cbd5e1","#fcd34d",C[2]]); ax.set_ylabel("Mean earnings per day (\u20b9)"); ax.set_title("Day planner: earnings of three strategies (300 instances, 25 jobs)")
for i,v in enumerate(val): ax.text(i,v+20,f"{v:.0f}",ha="center",fontsize=8)
save("fig46.png")

# V7 greedy gap vs workers
ms=[20,25,30,40,60,80]; gap=[]
for m in ms:
    gs=[]
    for s in range(30):
        J,W=gen(20,m,s); c=cost(J,W); g=greedy_matching(c)[1]; h=hungarian(c)[1]; gs.append(100*(g-h)/h)
    gap.append(np.mean(gs))
R['v7']=dict(m=ms,gap=gap)
fig,ax=plt.subplots(figsize=(6.4,3)); ax.plot(ms,gap,"-o",color=C[4]); ax.set_xlabel("Number of workers (m) for 20 jobs"); ax.set_ylabel("Greedy extra cost over optimal (%)"); ax.set_title("How much worse is Greedy as the worker pool grows?"); ax.set_ylim(0,max(gap)*1.2); save("fig47.png")

# worked examples
rr=random.Random(3)
while True:
    a=[[rr.randint(2,15) for _ in range(4)] for _ in range(4)]
    ga,gt=greedy_matching(a); ha,ht=hungarian(a)
    if gt-ht>=4: break
R['ex1']=dict(a=a,ga=ga,gt=gt,ha=ha,ht=ht)
city={'Hub':[('Market',5),('School',9)],'Market':[('Hub',5),('Temple',4),('School',3),('Bus Stand',8)],'School':[('Hub',9),('Market',3),('Temple',6),('Park',11)],'Temple':[('Market',4),('School',6),('Hospital',7)],'Bus Stand':[('Market',8),('Hospital',3),('Colony',6)],'Hospital':[('Temple',7),('Bus Stand',3),('Park',5)],'Park':[('Hospital',5),('School',11),('Colony',4)],'Colony':[('Bus Stand',6),('Park',4)]}
trace=[];dist={k:float('inf') for k in city};dist['Hub']=0;pq=[(0,'Hub')];done=[]
while pq:
    d,u=heapq.heappop(pq)
    if d>dist[u]: continue
    done.append((u,d))
    for v,w in city[u]:
        if d+w<dist[v]: dist[v]=d+w; heapq.heappush(pq,(dist[v],v))
    trace.append((u,d,dict(dist)))
R['ex2']=dict(order=done,trace=[(u,d,{k:(None if v==float('inf') else v) for k,v in ds.items()}) for u,d,ds in trace])
json.dump(R,open("results.json","w"),indent=1,default=float)
print(json.dumps({k:R[k] for k in ['v2','v3','v4','v5','v6','v7','ex1']},default=float)[:3000])
print(R['ex2']['order'])
