from core import *
for f in BOUNDS:
    assert abs(fitness(np.full((1,10),1 if f=='Rosenbrock' else 0),f)[0])<1e-12
    for alg in ['WOA','DE']:
        p=initial(f,30,10,42); a=Optimizer(alg,f,p,50,99); b=Optimizer(alg,f,p,50,99)
        for _ in range(50):a.step();b.step()
        assert np.array_equal(a.history,b.history);assert a.evals==1530;assert np.all(np.diff(a.history)<=0); assert np.allclose(a.score,fitness(a.best,f));assert np.isfinite(a.x).all()
print('All core tests passed.')
