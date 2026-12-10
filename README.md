# WOA vs DE — Nature Inspired Computing AAT

## Launch on a laptop
Install Python 3.10+; unzip the folder, open a terminal inside it and run:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal. Choose Live simulation, select a function, click Start / resume. Pause, Step and Reset are available. Comparative analysis includes actual saved results; rerun if desired. The simulation is 2D for visualization; the quantitative experiments use 10, 30 and 50 dimensions. All movements use actual algorithm updates, not illustrative animation.

## Reproduce
`python test_core.py` and `python experiment.py` regenerate the experiments. Run `python make_charts.py` to regenerate plots and comparison statistics. All seeds are fixed; timing varies by machine. The full experiment uses 30 paired seeds, 30 candidates, 200 updates and 6,030 evaluations per run. WOA uses scalar coefficients per candidate, synchronous population updates and best-so-far memory; DE uses DE/rand/1/bin, F=.8, CR=.9, synchronous greedy selection. Both clip out-of-bounds coordinates. Success means final fitness <= 1e-6. Log plots floor zero at 1e-45. No parameter tuning was performed.

## References
- Mirjalili & Lewis (2016), The Whale Optimization Algorithm, https://doi.org/10.1016/j.advengsoft.2016.01.008
- Storn & Price (1997), Differential Evolution, https://doi.org/10.1023/A:1008202821328

## Verification status
Core numerical tests and full batch completed. Streamlit source syntax checked; the package was unavailable in the build environment, so browser execution has not been verified here. Install dependencies locally before demonstrating. The report template has not yet been supplied.
