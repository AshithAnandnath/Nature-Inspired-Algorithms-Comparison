import numpy as np
BOUNDS={'Sphere':(-5.12,5.12),'Rastrigin':(-5.12,5.12),'Rosenbrock':(-5,10),'Ackley':(-32.768,32.768)}
def fitness(x,name):
    x=np.asarray(x); d=x.shape[-1]
    if name=='Sphere': return np.sum(x*x,axis=-1)
    if name=='Rastrigin': return np.maximum(0,10*d+np.sum(x*x-10*np.cos(2*np.pi*x),axis=-1))
    if name=='Rosenbrock': return np.sum(100*(x[...,1:]-x[...,:-1]**2)**2+(1-x[...,:-1])**2,axis=-1)
    if name=='Ackley': return np.maximum(0,-20*np.exp(-.2*np.sqrt(np.mean(x*x,axis=-1)))-np.exp(np.mean(np.cos(2*np.pi*x),axis=-1))+20+np.e)
    raise ValueError(name)
def initial(name,n,d,seed):
    return np.random.default_rng(seed).uniform(*BOUNDS[name],size=(n,d))
class Optimizer:
    def __init__(self,algorithm,name,pop,steps,seed):
        self.algorithm=algorithm; self.name=name; self.x=pop.copy(); self.n,self.d=pop.shape; self.steps=steps; self.rng=np.random.default_rng(seed); self.t=0
        self.y=fitness(self.x,name); self.best=self.x[self.y.argmin()].copy(); self.score=float(self.y.min()); self.history=[self.score]; self.evals=self.n
    def step(self):
        if self.t>=self.steps:return
        r=self.rng; n,d=self.n,self.d; x=self.x; lo,hi=BOUNDS[self.name]
        if self.algorithm=='WOA':
            a=2*(1-self.t/max(1,self.steps-1)); A=a*(2*r.random((n,1))-1); C=2*r.random((n,1)); p=r.random((n,1)); l=r.uniform(-1,1,(n,1)); ref=np.where(abs(A)<1,self.best,x[r.integers(n,size=n)])
            z=np.where(p<.5,ref-A*abs(C*ref-x),abs(self.best-x)*np.exp(l)*np.cos(2*np.pi*l)+self.best)
            self.x=np.clip(z,lo,hi); self.y=fitness(self.x,self.name)
        elif self.algorithm=='DE':
            # Random ranks select three distinct donors, excluding target.
            ranks=r.random((n,n)); np.fill_diagonal(ranks,np.inf); ids=np.argsort(ranks,axis=1)[:,:3]; u,v,w=x[ids[:,0]],x[ids[:,1]],x[ids[:,2]]
            mutant=np.clip(u+.8*(v-w),lo,hi); mask=r.random((n,d))<.9; mask[np.arange(n),r.integers(d,size=n)]=True
            trial=np.where(mask,mutant,x); fy=fitness(trial,self.name); keep=fy<=self.y; self.x=np.where(keep[:,None],trial,x); self.y=np.where(keep,fy,self.y)
        else: raise ValueError(self.algorithm)
        i=self.y.argmin(); val=float(self.y[i]);
        if val<self.score:self.score=val; self.best=self.x[i].copy()
        self.t+=1; self.evals+=n; self.history.append(self.score)
