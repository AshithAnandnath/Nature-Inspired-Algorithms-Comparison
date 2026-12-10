from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from scipy.stats import wilcoxon
p=Path(__file__).parent; g=p/'graphs';g.mkdir(exist_ok=True);raw=pd.read_csv(p/'results/raw_runs.csv');h=pd.read_csv(p/'results/histories.csv'); rows=[]
for (f,d),r in raw.groupby(['function','dimension']):
    v=r.pivot(index='seed',columns='algorithm',values='fitness'); rows.append(dict(function=f,dimension=d,woa_wins=int((v.WOA<v.DE).sum()),de_wins=int((v.DE<v.WOA).sum()),ties=int((v.DE==v.WOA).sum()),p=wilcoxon(v.WOA,v.DE).pvalue))
    plt.figure(figsize=(7,4));
    for a in ['WOA','DE']:
        z=h[(h.function==f)&(h.dimension==d)&(h.algorithm==a)].iloc[:,4:].to_numpy();plt.semilogy(np.maximum(np.median(z,axis=0),1e-45),label=a)
    plt.title(f'{f}, {d}D — median convergence');plt.xlabel('Iteration');plt.ylabel('Best fitness (log scale)');plt.legend();plt.tight_layout();plt.savefig(g/f'{f}_{d}D.png',dpi=140);plt.close()
s=pd.DataFrame(rows); order=np.argsort(s.p.to_numpy()); adj=np.maximum.accumulate(s.p.to_numpy()[order]*(len(s)-np.arange(len(s))));s['holm_p']=np.nan;s.loc[order,'holm_p']=np.minimum(adj,1);s.to_csv(p/'results/comparison.csv',index=False)
print(s.to_string(index=False))
