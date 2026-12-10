# WOA vs DE — Nature Inspired Computing AAT

This undergraduate project compares the Whale Optimization Algorithm and Differential Evolution on Sphere, Rastrigin, Rosenbrock and Ackley. Each function has a known minimum value of zero.

## Run the dashboard

From the checkout on Windows, with Python 3.10 or later installed, run

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The app requires Streamlit 1.37 or later for periodic fragment updates.

- **Live simulation** starts paused with 20 candidates, 50 iterations and seed 42. Start / resume runs both algorithms. Pause holds their state and Step advances each by one iteration. Reset returns to the same seeded population. Changing the function, population, iteration limit or seed starts a fresh run. The progress line counts objective evaluations per algorithm, including the starting population.
- **Comparative analysis** reads the original run records and convergence histories from `results/`. Choose a function and dimension. Combined convergence and distribution plots share a log axis. Individual views give each algorithm its own axis and show final fitness distributions on a linear scale. The table uses raw fitness, scientific notation where needed, and sample standard deviation. Expand the full experiment summary to download raw results and summary statistics. Re-run full experiment computes a new batch for the current session.
- **Algorithm theory** explains optimization, both update rules, the benchmark landscapes and how to interpret the results.

In Live simulation, **2D Contour View** is the default. Switch to **3D Surface View** to rotate and zoom a sampled objective surface. Its height is fitness for the same two variables. Both views use the same population, best point and history. The best marker is a star in 2D and a diamond in 3D. The animation displays up to four optimizer updates per frame and keeps every iteration in the convergence history. Step always applies one update.

## Experimental design and interpretation

Each of the four functions was tested at 10, 30 and 50 dimensions. Each pair of algorithms used the same initial 30 candidates for each of 30 seeds. With 200 updates, each run used 30 × (1 + 200) = 6,030 objective evaluations, giving 360 pairs and 720 runs. A run succeeds if final fitness is at most 10⁻⁶.

WOA uses scalar coefficients per candidate, synchronous updates and best-so-far memory. DE/rand/1/bin uses F = 0.8, CR = 0.9, three distinct donors excluding the target, one forced mutant coordinate and synchronous greedy selection. Both clip coordinates to the benchmark bounds. Rosenbrock has its minimum at all ones and the other three at all zeros.

WOA recorded lower final fitness in all 360 pairs. Three origin-centered optima may favor WOA’s update geometry. DE’s settings were fixed, and higher-dimensional searches may benefit from more candidates or evaluations. Runtime depends on the machine and implementation.

On 10D Sphere, both median histories begin at 44.09. DE finishes at 0.03829 while WOA reaches 5.43 × 10⁻³⁷. The shared log axis compresses DE’s improvement, and the DE median also genuinely stays level across 57 of the 200 transitions. DE’s middle half finishes between 0.02437 and 0.05217. Compare those raw quartiles with the known minimum when discussing consistency and accuracy. Log charts display values below 10⁻⁴⁵ at that floor.

## Test and reproduce

```powershell
.\.venv\Scripts\python -m unittest discover -v
```

To deliberately regenerate the experiment files, run `python experiment.py` and then `python make_charts.py` using the project environment. The second command regenerates the PNGs and paired Wilcoxon statistics with Holm correction. Seeds are fixed and timings vary. The simulation and tests can run directly from a clean checkout using the committed results.

## References

- Mirjalili & Lewis (2016). [The Whale Optimization Algorithm](https://doi.org/10.1016/j.advengsoft.2016.01.008).
- Storn & Price (1997). [Differential Evolution](https://doi.org/10.1023/A:1008202821328).
