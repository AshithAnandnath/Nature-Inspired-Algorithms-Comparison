import time, pathlib
import numpy as np,pandas as pd
from core import *
def run_experiments(runs=30, dims=(10,30,50), steps=200,n=30):
    rows=[]; histories=[]
    for name in BOUNDS:
        for d in dims:
            for seed in range(runs):
                pop=initial(name,n,d,seed)
                for alg in (('WOA','DE') if seed%2==0 else ('DE','WOA')):
                    start=time.perf_counter(); opt=Optimizer(alg,name,pop,steps,10000+seed)
                    for _ in range(steps):opt.step()
                    elapsed=time.perf_counter()-start
                    assert opt.evals==n*(steps+1) and np.isfinite(opt.history).all() and np.all(np.diff(opt.history)<=0)
                    assert np.all(opt.x>=BOUNDS[name][0]) and np.all(opt.x<=BOUNDS[name][1])
                    rows.append(dict(function=name,dimension=d,seed=seed,algorithm=alg,fitness=opt.score,seconds=elapsed,evaluations=opt.evals,success=opt.score<=1e-6))
                    histories.append(dict(function=name,dimension=d,seed=seed,algorithm=alg,**{str(i):v for i,v in enumerate(opt.history)}))
    return pd.DataFrame(rows),pd.DataFrame(histories)
def summarize(raw):
    return raw.groupby(['function','dimension','algorithm']).agg(best=('fitness','min'),mean=('fitness','mean'),median=('fitness','median'),worst=('fitness','max'),std=('fitness','std'),mean_seconds=('seconds','mean'),success_rate=('success','mean')).reset_index()
if __name__=='__main__':
    p=pathlib.Path(__file__).parent/'results';p.mkdir(exist_ok=True)
    raw,h=run_experiments();raw.to_csv(p/'raw_runs.csv',index=False);h.to_csv(p/'histories.csv',index=False);summarize(raw).to_csv(p/'summary.csv',index=False)
    print(summarize(raw).to_string(index=False))
