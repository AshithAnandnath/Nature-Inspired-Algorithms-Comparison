import streamlit as st
import numpy as np,pandas as pd,plotly.graph_objects as go,time
from pathlib import Path
from core import BOUNDS,fitness,initial,Optimizer
from experiment import run_experiments,summarize
st.set_page_config(page_title='WOA vs DE Simulator',layout='wide')
st.title('WOA vs DE | Optimization Simulator')
st.caption('Nature Inspired Computing • AAT • Lower fitness is better')
mode=st.sidebar.radio('Mode',['Live simulation','Comparative analysis','Algorithm theory'])
if mode=='Live simulation':
    name=st.sidebar.selectbox('Benchmark',list(BOUNDS)); n=st.sidebar.slider('Population',4,100,30); steps=st.sidebar.slider('Iterations',10,300,100); seed=st.sidebar.number_input('Seed',0,100000,42); delay=st.sidebar.slider('Delay (ms)',0,500,80)
    key=(name,n,steps,seed)
    def reset():
        pop=initial(name,n,2,seed); st.session_state.opts=[Optimizer(a,name,pop,steps,seed+10000) for a in ['WOA','DE']]; st.session_state.config=key; st.session_state.running=False
    if st.session_state.get('config')!=key:reset()
    a,b,c,d=st.columns(4)
    if a.button('Start / resume'):st.session_state.running=True
    if b.button('Pause'):st.session_state.running=False
    if c.button('Step'): 
        st.session_state.running=False
        for o in st.session_state.opts:o.step()
    if d.button('Reset'):reset()
    opts=st.session_state.opts
    if st.session_state.running:
        for o in opts:o.step()
    lo,hi=BOUNDS[name]; q=np.linspace(lo,hi,120); X,Y=np.meshgrid(q,q); Z=np.log10(1+fitness(np.stack([X,Y],axis=-1),name)); target=1 if name=='Rosenbrock' else 0
    cols=st.columns(2)
    for col,o in zip(cols,opts):
        with col:
            st.subheader(o.algorithm); st.metric('Best fitness',f'{o.score:.6g}'); fig=go.Figure(go.Contour(x=q,y=q,z=Z,colorscale='Viridis',showscale=False)); fig.add_scatter(x=o.x[:,0],y=o.x[:,1],mode='markers',name='Population',marker=dict(color='white',size=7,line=dict(color='black',width=1))); fig.add_scatter(x=[target],y=[target],mode='markers',name='True optimum',marker=dict(symbol='x',size=13,color='red')); fig.add_scatter(x=[o.best[0]],y=[o.best[1]],mode='markers',name='Best found',marker=dict(symbol='star',size=13,color='orange')); fig.update_layout(height=410,xaxis_range=[lo,hi],yaxis_range=[lo,hi],margin=dict(l=10,r=10,t=10,b=10)); st.plotly_chart(fig,use_container_width=True)
    st.progress(opts[0].t/steps,text=f'Iteration {opts[0].t}/{steps} • {opts[0].evals} evaluations per algorithm')
    fig=go.Figure()
    for o in opts:fig.add_scatter(y=np.maximum(o.history,1e-45),name=o.algorithm)
    fig.update_layout(yaxis_type='log',xaxis_title='Iteration',yaxis_title='Best-so-far fitness (log scale)'); st.plotly_chart(fig,use_container_width=True)
    st.caption('Contour colors represent log(1 + fitness). White dots are current candidates; star is best found; red cross is true optimum. Zero fitness is plotted at 10⁻⁴⁵ on the log chart.')
    if st.session_state.running and opts[0].t<steps:time.sleep(delay/1000);st.rerun()
    else:st.session_state.running=False
elif mode=='Comparative analysis':
    p=Path(__file__).parent/'results'; raw=pd.read_csv(p/'raw_runs.csv'); h=pd.read_csv(p/'histories.csv')
    st.write('Default: 30 seeds × 4 functions × 3 dimensions × 2 algorithms. Population 30; 200 updates; 6,030 evaluations per run.')
    if st.button('Re-run full experiment'):
        with st.spinner('Executing benchmarks'):raw,h=run_experiments();st.session_state.batch=(raw,h)
    if 'batch' in st.session_state:raw,h=st.session_state.batch
    s=summarize(raw);st.dataframe(s,use_container_width=True);st.download_button('Download raw results',raw.to_csv(index=False),'raw_runs.csv');st.download_button('Download summary',s.to_csv(index=False),'summary.csv')
    f=st.selectbox('Function',list(BOUNDS)); dim=st.selectbox('Dimension',[10,30,50]); r=raw[(raw.function==f)&(raw.dimension==dim)]; hh=h[(h.function==f)&(h.dimension==dim)]
    fig=go.Figure(); box=go.Figure(); runtime=go.Figure()
    for alg in ['WOA','DE']:
        subset=r[r.algorithm==alg]; v=hh[hh.algorithm==alg].iloc[:,4:].to_numpy(float);fig.add_scatter(y=np.maximum(np.median(v,axis=0),1e-45),name=alg);box.add_box(y=np.maximum(subset.fitness,1e-45),name=alg);runtime.add_bar(x=[alg],y=[subset.seconds.mean()],name=alg)
    fig.update_layout(title='Median convergence',yaxis_type='log',xaxis_title='Iteration',yaxis_title='Best fitness');box.update_layout(title='Final fitness distribution',yaxis_type='log');runtime.update_layout(title='Mean runtime (seconds)');st.plotly_chart(fig);st.plotly_chart(box);st.plotly_chart(runtime)
    st.write('Lower mean fitness:',r.groupby('algorithm').fitness.mean().idxmin());st.caption('Runtime is hardware and implementation dependent; no universal winner is implied.')
else:
    st.markdown('''### WOA\nEncircle a reference: X′ = Xref − A |C Xref − X|. A = a(2r−1), C = 2r, a decreases from 2 to 0. When |A| ≥ 1 use a random whale; otherwise use the best. With probability 0.5 use the spiral X′ = best + |best−X| exp(l) cos(2πl).\n### DE/rand/1/bin\nMutation: V = Xr1 + 0.8(Xr2 − Xr3). Crossover: independently copy mutant coordinates with probability 0.9, forcing at least one. Selection: accept the trial if its fitness is no worse.\n### Fairness\nIdentical starting populations, equal evaluation budgets, 30 paired seeds, clipping to bounds. All four global minimum values are zero; Rosenbrock is at all ones, others at all zeros.''')
