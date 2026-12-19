"""Run from this folder with Python 3.10+ and NumPy. No retraining."""
import numpy as np,json,csv,math,os,sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
import ed_env as ed, outreach_env as van
def model(name):
    w={k:np.asarray(v) for k,v in json.load(open(os.path.join(ROOT,'models',name+'_dqn.json')))['weights'].items()}
    def predict(x):
        for i in '123':
            x=x@w['W'+i]+w['b'+i]
            if i!='3':x=np.maximum(x,0)
        return x
    return predict
D,V=model('ed'),model('outreach')
def dispatch(e):
    return int(np.argmax(np.where(e.valid(),D(e.obs()),-np.inf)))
class Matched(ed.ED):
    # Draw hidden duration at arrival, independent of dispatch order.
    def arrivals(self):
        sizes=list(map(len,self.queues))
        super().arrivals()
        for c,q in enumerate(self.queues):
            for _ in range(len(q)-sizes[c]):
                mu=math.log(ed.TREAT_MIN[c]/ed.STEP_MIN)-.125
                self.times[c].append(max(1,round(self.rng.lognormal(mu,.5))))
    def assign(self,d,c):
        self.seen.append((c,self.t-self.queues[c].pop(0)))
        self.busy[d]=self.times[c].pop(0)
def day(seed,n,d,policy):
    e=Matched(seed,n,d).reset()
    e.times=[[] for _ in range(5)]
    for t in range(ed.DAY+10000):
        e.t=t
        if t<ed.DAY:e.arrivals()
        elif not any(e.queues):break
        for i in range(d):
            if not e.busy[i] and any(e.queues):e.assign(i,ed.shield(e,policy(e)))
        e.busy=[max(0,b-1) for b in e.busy]
    assert not any(e.queues)
    # Keep model inputs unchanged. Score every arrival using minutes, including overnight waits.
    return [len(e.seen),100*np.mean([w*5<=ed.TARGET_MIN[c] for c,w in e.seen]),np.median([5*w for c,w in e.seen]),np.percentile([5*w for c,w in e.seen],90)]
def reserve(e,targets):
    # Centralised baseline. Keep a town reserved until cleared. Prefer high throughput per remaining step.
    used={k for k in targets if k is not None and e.pop[k]>0}
    actions=[]
    for i,p in enumerate(e.vans):
        k=targets[i]
        if k is None or not e.pop[k]:
            best=0;k=None
            for j,dist in enumerate(abs(e.towns-p).sum(1)):
                if j in used or not e.pop[j]:continue
                travel=max(0,dist-1)
                count=min(e.pop[j],van.CAP*max(0,van.STEPS-e.t-travel))
                if not count:continue
                value=count/(travel+math.ceil(count/van.CAP))
                if value>best:best=value;k=j
            targets[i]=k
            if k is not None:used.add(k)
        if k is None:actions.append(4);continue
        x,y=e.towns[k]-p
        actions.append(2 if x>0 else 3 if x<0 else 1 if y>0 else 0 if y<0 else 4)
    return actions
def coverage(seed,mode):
    e=van.Env(seed);obs=e.reset();targets=[None]*van.N_VANS
    for _ in range(van.STEPS):
        acts=V(obs).argmax(1) if mode=='dqn' else van.split_greedy_policy(e) if mode=='split' else reserve(e,targets)
        obs,_,_,_=e.step(acts)
    return 100*(1-e.pop.sum()/e.total)
if __name__=='__main__':
    with open('ed.csv','w') as f:
        out=csv.writer(f);out.writerow(['rate','doctors','seed','arrivals','strict_pct','strict_median','strict_p90','dqn_pct','dqn_median','dqn_p90'])
        for n,d in [(130,4),(150,4),(110,3),(165,5)]:
            for seed in range(41000,41050):
                a,b=[day(seed,n,d,p) for p in (ed.strict,dispatch)]
                assert a[0]==b[0]
                out.writerow([n,d,seed,*a,*b[1:]])
    with open('vans.csv','w') as f:
        out=csv.writer(f);out.writerow(['seed','dqn','split','reserved'])
        for seed in range(51000,51100):
            out.writerow([seed]+[coverage(seed,p) for p in ('dqn','split','reserved')])
