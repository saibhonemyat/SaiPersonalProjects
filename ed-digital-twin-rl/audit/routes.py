"""Joint planner for the original three-van, twelve-town simulator."""
from benchmark import van,coverage
import numpy as np,csv
def plan(e):
    n=len(e.pop);size=1<<n;full=size-1
    assert len(e.vans)==3 and n==12
    dist=np.abs(np.vstack((e.towns,e.vans))[:,None,:]-e.towns).sum(2).astype(int)
    cost=np.maximum(0,dist-1).tolist()
    demand=e.pop.astype(int).tolist()
    cap=van.CAP
    def options(start):
        scores=np.zeros(size,dtype=int);paths=[()]*size
        fastest={}
        def visit(pos,left,mask,total,path):
            key=(pos,mask)
            if fastest.get(key,-1)>=left:return
            fastest[key]=left
            for j in range(n):
                if mask>>j&1:continue
                avail=left-cost[pos][j]
                if avail<=0:continue
                m=mask|1<<j
                amount=total+min(demand[j],cap*avail)
                if amount>scores[m]:scores[m]=amount;paths[m]=path+(j,)
                remaining=avail-(demand[j]+cap-1)//cap
                if remaining>0:visit(j,remaining,m,amount,path+(j,))
        visit(start,van.STEPS,0,0,())
        # Best feasible subset within each allocated set.
        idx=np.arange(size)
        for j in range(n):
            prev=idx^(1<<j);use=idx[((idx>>j)&1==1)&(scores[prev]>scores)]
            scores[use]=scores[prev[use]]
            for k in use:paths[k]=paths[k^(1<<j)]
        return scores,paths
    a,b,c=[options(n+i) for i in range(3)]
    best=-1
    for i in np.flatnonzero(a[0]):
        if not a[1][i] or len(a[1][i])!=int(i).bit_count():continue
        free=full^int(i)
        js=SUB[free]
        vals=b[0][js]+c[0][free^js]
        j=int(js[vals.argmax()])
        score=a[0][i]+b[0][j]+c[0][free^j]
        if score>best:
            best=score;routes=[list(a[1][i]),list(b[1][j]),list(c[1][free^j])]
    return routes,best
def subsets(m):
    k=m
    while k:
        yield k;k=(k-1)&m
    yield 0
SUB=[np.array(list(subsets(m))) for m in range(4096)]
def replay(seed):
    e=van.Env(seed);e.reset()
    earliest=np.maximum(0,np.abs(e.vans[:,None,:]-e.towns).sum(2).min(1)-1)
    bound=min(e.total,van.CAP*(3*van.STEPS-earliest.sum()))
    paths,pred=plan(e)
    for _ in range(van.STEPS):
        acts=[]
        for p,route in zip(e.vans,paths):
            while route and e.pop[route[0]]==0:route.pop(0)
            if not route:acts.append(4);continue
            x,y=e.towns[route[0]]-p
            acts.append(2 if x>0 else 3 if x<0 else 1 if y>0 else 0 if y<0 else 4)
        e.step(acts)
    actual=e.total-e.pop.sum()
    assert actual<=bound
    return 100*actual/e.total,100*bound/e.total
if __name__=='__main__':
    with open('routes.csv','w') as f:
        w=csv.writer(f);w.writerow(['seed','DQN','split','reserved','joint','upper'])
        for seed in range(72000,72100):
            w.writerow([seed]+[coverage(seed,k) for k in ('dqn','split','reserved')]+list(replay(seed)));f.flush()
