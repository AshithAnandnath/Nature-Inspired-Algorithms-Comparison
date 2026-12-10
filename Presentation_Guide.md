# Classroom demonstration and report notes
1. Open Live simulation, select Sphere, 30 agents, 100 iterations, seed 42. Explain the red optimum marker, white candidates and orange best-so-far marker. Start, pause, step, resume. Repeat on Rastrigin and Rosenbrock.
2. WOA: encircle best candidate, search around random candidate, or spiral around best. DE: mutate three distinct donor vectors, crossover with target, retain better trial. Both minimize the same function.
3. Open Comparative analysis. Explain 30 paired seeds, 30 candidates, 200 updates, 10/30/50 dimensions and 6,030 evaluations per run. The 2D demo is separate from this scientific experiment.
4. Results: WOA had lower final fitness in all 360 paired trials under these fixed settings. Neither reached the 1e-6 success threshold on Rosenbrock. All Sphere and Ackley WOA runs succeeded; 89/90 Rastrigin WOA runs succeeded. DE had no successes under this budget. This is not universal superiority: three functions have an optimum at the origin, WOA can collapse toward the origin, and DE parameters/population were not tuned. The paired Wilcoxon tests with Holm correction are in comparison.csv. Runtime is machine dependent.
5. Report structure: abstract, problem, objectives, WOA and DE theory, benchmark formulas, experiment design, simulation screenshots, summary tables, convergence plots, discussion, limitations, conclusion, references (README). Instructor template pending.

## Viva questions
- Why use benchmarks? Their known optimum lets us quantify error without external data.
- Why repeated runs? Both optimizers use randomness; repeated trials measure consistency.
- Why equal evaluation budgets? To compare search quality under the same amount of objective evaluation work.
- Why log convergence? It displays orders of magnitude of improvement clearly.
- Is WOA always better? No; our evidence only supports the fixed functions, dimensions, settings and budget tested.
