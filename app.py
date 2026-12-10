from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import BOUNDS, Optimizer, fitness, initial
from experiment import run_experiments, summarize

ALGORITHMS = ("WOA", "DE")
COLORS = {"WOA": "#247dc1", "DE": "#d57722"}
FLOOR = 1e-45
RESULTS = Path(__file__).parent / "results"


@st.cache_data
def landscape(name, surface):
    resolution = 161 if name == "Ackley" else 81
    q = np.linspace(*BOUNDS[name], resolution)
    x, y = np.meshgrid(q, q)
    values = fitness(np.stack([x, y], axis=-1), name)
    return q, values if surface else np.log10(1 + values)


def population_chart(opt, surface):
    q, z = landscape(opt.name, surface)
    target = 1 if opt.name == "Rosenbrock" else 0
    layer = go.Surface if surface else go.Contour
    fig = go.Figure(layer(x=q, y=q, z=z, colorscale="Viridis", showscale=False,
                          hoverinfo="skip", **({"opacity": 0.82} if surface else {})))
    markers = [
        ("Population", opt.x, opt.y, "circle", "white", 7),
        ("Global optimum", np.array([[target, target]]), [0.0], "x", "#df4040", 13),
        ("Best found", opt.best[None, :], [opt.score], "star", "#ffc34a", 14),
    ]
    for label, points, heights, symbol, color, size in markers:
        marker = dict(symbol=symbol, size=size, color=color, line=dict(color="#303030", width=1))
        coords = dict(x=points[:, 0], y=points[:, 1], name=label)
        if surface:
            marker.update(size=size / 1.5, symbol="diamond" if symbol == "star" else symbol)
            fig.add_scatter3d(**coords, z=heights, mode="markers", marker=marker)
        else:
            fig.add_scatter(**coords, mode="markers", marker=marker)
    xaxis = dict(title="First variable (x₁)", range=BOUNDS[opt.name])
    yaxis = dict(title="Second variable (x₂)", range=BOUNDS[opt.name])
    if surface:
        fig.update_layout(scene=dict(xaxis=xaxis, yaxis=yaxis, zaxis_title="Objective value",
                                     uirevision=opt.name))
    else:
        fig.update_layout(xaxis=xaxis, yaxis=yaxis)
    fig.update_layout(height=400, margin=dict(l=4, r=4, t=8, b=4),
                      legend=dict(orientation="h"))
    return fig


def convergence(histories, title):
    fig = go.Figure()
    for alg, values in histories.items():
        fig.add_scatter(y=np.maximum(values, FLOOR), mode="lines", name=alg,
                        customdata=values, hovertemplate="Iteration %{x}<br>Fitness %{customdata:.5g}",
                        line=dict(color=COLORS[alg]))
    fig.update_layout(title=title, xaxis_title="Iteration", yaxis_title="Best-so-far fitness",
                      yaxis_type="log")
    return fig


def reset(config):
    name, n, steps, seed = config
    pop = initial(name, n, 2, seed)
    st.session_state.opts = [Optimizer(a, name, pop, steps, seed + 10000) for a in ALGORITHMS]
    st.session_state.config = config
    st.session_state.running = False


def advance():
    for opt in st.session_state.opts:
        opt.step()


def set_running(value):
    st.session_state.running = value


def conclusion(values, metric):
    woa, de = (values[a] for a in ALGORITHMS)
    if woa == de:
        return f"WOA and DE have equal {metric}."
    winner = "WOA" if woa < de else "DE"
    return f"{winner} achieved lower {metric} under the selected configuration."


def live():
    name = st.sidebar.selectbox("Benchmark", list(BOUNDS))
    n = st.sidebar.slider("Population", 4, 100, 20)
    steps = st.sidebar.slider("Iterations", 10, 300, 50)
    seed = st.sidebar.number_input("Seed", 0, 100000, 42)
    delay = st.sidebar.slider("Refresh interval (ms)", 600, 2000, 800, step=100)
    config = (name, n, steps, seed)
    if st.session_state.get("config") != config:
        reset(config)
    opts = st.session_state.opts
    running = st.session_state.running
    done = opts[0].t == steps
    st.header(f"{name} · Live simulation")
    view = st.radio("Visualization", ["2D Contour View", "3D Surface View"], horizontal=True)
    surface = view == "3D Surface View"
    controls = st.columns(4)
    controls[0].button("Start / resume", on_click=set_running, args=(True,), disabled=running or done)
    controls[1].button("Pause", on_click=set_running, args=(False,), disabled=not running)
    controls[2].button("Step", on_click=advance, disabled=running or done)
    controls[3].button("Reset", on_click=reset, args=(config,))

    # Full page renders only display state. Batch a few updates per animation frame.
    first_render = True

    interval = max(delay, 1200) if surface else delay

    @st.fragment(run_every=interval / 1000 if running else None)
    def frame():
        nonlocal first_render
        if st.session_state.running and not first_render:
            for _ in range(min(4, steps - opts[0].t)):
                advance()
            if opts[0].t == steps:
                set_running(False)
                st.rerun()
        first_render = False
        t = opts[0].t
        status = "Completed" if t == steps else "Running" if st.session_state.running else "Paused"
        st.progress(t / steps, text=f"{status} · Iteration {t}/{steps} · {opts[0].evals:,} evaluations per algorithm")
        for col, opt in zip(st.columns(2), opts):
            with col:
                st.metric(f"{opt.algorithm} · Best fitness", f"{opt.score:.6g}")
                st.plotly_chart(population_chart(opt, surface), key=f"live_{opt.algorithm}_{view}")
        if surface:
            st.caption("Height is objective value for the same two decision variables. Dots show current candidates, the cross marks the known optimum and the diamond marks the best point found. Drag to rotate and scroll to zoom.")
        else:
            st.caption("Dots show current candidates. The cross marks the known optimum and the star marks the best point found. Contour colors show log₁₀(1 + fitness).")
        if t == steps:
            st.success(conclusion({o.algorithm: o.score for o in opts}, "final fitness"))
        fig = convergence({o.algorithm: o.history for o in opts}, "Live convergence")
        st.plotly_chart(fig, key="live_convergence")
        st.caption("The log axis displays fitness below 10⁻⁴⁵ at its floor. Hover for the recorded value.")

    frame()


@st.cache_data
def saved_results():
    return (pd.read_csv(RESULTS / "raw_runs.csv", float_precision="round_trip"),
            pd.read_csv(RESULTS / "histories.csv", float_precision="round_trip"))


def distribution(samples, individual):
    fig = go.Figure()
    for alg, values in samples.items():
        fig.add_box(name=alg, y=values if individual else np.maximum(values, FLOOR),
                    marker_color=COLORS[alg], boxpoints="all", jitter=0.25)
    fig.update_layout(title="Final fitness distribution", yaxis_title="Final fitness",
                      yaxis_type="linear" if individual else "log", boxmode="group")
    return fig


LIMITATIONS = (
    "Sphere, Rastrigin and Ackley have their optimum at the origin. WOA’s encircling "
    "update can favor that location. Rosenbrock’s optimum is at all ones. DE uses fixed "
    "F = 0.8 and CR = 0.9. A larger population or evaluation budget may change its "
    "performance in higher dimensions. These runs do not isolate the cause of a win."
)


def compare():
    st.header("Comparative analysis")
    st.caption("Four functions · Three dimensions · 30 paired seeds · 30 candidates · "
               "200 iterations · 6,030 objective evaluations per algorithm run")
    if st.button("Re-run full experiment"):
        with st.spinner("Executing benchmarks"):
            st.session_state.batch = run_experiments()
    raw, hist = st.session_state.batch if "batch" in st.session_state else saved_results()
    summary = summarize(raw)
    left, right = st.columns(2)
    name = left.selectbox("Function", list(BOUNDS))
    dim = right.selectbox("Dimension", [10, 30, 50])
    rows = raw[(raw.function == name) & (raw.dimension == dim)]
    histories = hist[(hist.function == name) & (hist.dimension == dim)]
    stats = summary[(summary.function == name) & (summary.dimension == dim)].set_index("algorithm").copy()
    groups = rows.groupby("algorithm").fitness
    stats["Q1"] = groups.quantile(.25)
    stats["Q3"] = groups.quantile(.75)
    st.subheader(f"{name} · {dim} dimensions · {len(rows)} runs")
    st.write("All four objectives are minimized. Lower fitness is better. Each mean uses the final best fitness from each seed.")
    st.success(conclusion(stats["mean"], "mean final fitness"))
    for col, alg in zip(st.columns(2), ALGORITHMS):
        col.metric(f"{alg} · Mean final fitness", f"{stats.loc[alg, 'mean']:.6g}")
    table = stats.drop(columns=["function", "dimension"]).rename(columns={"mean_seconds": "Mean time (s)", "std": "Sample SD",
                                  "success_rate": "Success rate"}).rename_axis("Algorithm")
    st.dataframe(table.style.format({col: "{:.5g}" for col in table} | {"Success rate": "{:.1%}"}))
    st.caption("Success is final fitness ≤ 10⁻⁶. Runtime depends on the implementation and hardware.")
    view = st.radio("Graph view", ["Combined comparison", "Individual algorithm views"], horizontal=True)
    individual = view == "Individual algorithm views"
    iteration_cols = sorted((c for c in histories if str(c).isdigit()), key=int)
    medians = {a: histories.loc[histories.algorithm == a, iteration_cols].median().to_numpy() for a in ALGORITHMS}
    samples = {a: groups.get_group(a).to_numpy() for a in ALGORITHMS}
    panels = [(a, [a]) for a in ALGORITHMS] if individual else [("combined", ALGORITHMS)]
    for panel, algs in panels:
        title = f"{panel} · Median convergence" if individual else "Median convergence"
        st.plotly_chart(convergence({a: medians[a] for a in algs}, title), key=f"compare_curve_{panel}")
    st.caption("Each point is the median best-so-far fitness across seeds. A shared log axis can compress an improving curve when the other spans many orders of magnitude. A horizontal segment indicates an unchanged plotted median. Values below 10⁻⁴⁵ share the display floor.")
    de = medians["DE"]
    st.write(f"DE’s median goes from {de[0]:.5g} to {de[-1]:.5g}. "
             f"It stays level across {np.count_nonzero(np.diff(de) == 0)} of "
             f"{len(de) - 1} iteration transitions.")
    for panel, algs in panels:
        st.plotly_chart(distribution({a: samples[a] for a in algs}, individual), key=f"compare_box_{panel}")
    st.caption("Each dot is one run. The box spans Q1 to Q3 and its center line is the median. A narrow box can reflect the shared scale or genuinely similar results. Low variation measures consistency. Accuracy depends on distance from the minimum fitness of zero. Individual boxes use a linear scale and raw values.")
    runtime = go.Figure()
    for alg in ALGORITHMS:
        runtime.add_bar(name=alg, x=[alg], y=[stats.loc[alg, "mean_seconds"]], marker_color=COLORS[alg])
    runtime.update_layout(title="Mean execution time", yaxis_title="Seconds per run")
    st.plotly_chart(runtime, key="compare_runtime")
    st.write(LIMITATIONS)
    with st.expander("Full experiment summary and CSV downloads"):
        st.dataframe(summary)
        st.download_button("Download raw results", raw.to_csv(index=False), "raw_runs.csv", "text/csv")
        st.download_button("Download summary", summary.to_csv(index=False), "summary.csv", "text/csv")


def theory():
    st.header("Algorithm theory")
    with st.expander("Optimization and Nature Inspired Computing", expanded=True):
        st.write("Optimization searches for decision variables that give the best objective value. Here fitness is the objective value, and lower is better. Nature Inspired Computing borrows search strategies from processes such as animal behavior and evolution.")
        st.write("A population is a set of candidate solutions. One iteration updates the population. Dimension counts the variables in each candidate. Exploration samples unfamiliar regions. Exploitation refines promising ones.")
    with st.expander("Whale Optimization Algorithm (WOA)"):
        st.write("WOA models encircling prey and swimming in a spiral. Half the time each candidate uses a reference point. It follows the best whale when |A| < 1 and explores around a randomly chosen whale otherwise.")
        st.code("X′ = ref − A |C ref − X|\nA = a(2r₁ − 1), C = 2r₂, a decreases from 2 to 0")
        st.write("The other move spirals around the best point. With l sampled uniformly from [−1, 1], the offset is |best − X| exp(l) cos(2πl). Applications include searching for engineering design parameters.")
    with st.expander("Differential Evolution (DE/rand/1/bin)"):
        st.write("Mutation adds a scaled difference to a third donor: V = X₁ + 0.8(X₂ − X₃). All three donors are distinct and exclude the target. Crossover copies each mutant coordinate with probability 0.9 and forces at least one. Selection keeps the trial if it matches or improves the target. Applications include fitting model parameters and tuning controllers.")
    with st.expander("Four benchmark landscapes"):
        st.write("A local minimum is best in its neighborhood. A global minimum is best across the domain. These four functions test different obstacles, each with a known minimum value of zero.")
        st.markdown("- **Sphere** is a smooth bowl centered at zero.\n- **Rastrigin** surrounds its global minimum at zero with many local minima.\n- **Rosenbrock** has a curved, narrow valley leading to all ones.\n- **Ackley** combines a nearly flat outer region with ripples and a central minimum at zero.")
    with st.expander("Reading the results and their limitations"):
        st.write("A descending convergence line shows improvement. A plateau means the recorded best stayed level. A box plot summarizes final fitness across seeds. Compare medians for typical performance, quartiles and sample standard deviations for variation, and success rates for how often the target was reached.")
        st.write("WOA has the lower mean in each original group because its final fitness was lower for every paired seed. Each pair starts at identical points and receives the same evaluation budget.")
        st.write(LIMITATIONS)



st.set_page_config(page_title="WOA vs DE Simulator", layout="wide")
st.title("WOA vs DE | Optimization Simulator")
st.caption("Nature Inspired Computing · Compare how two population-based algorithms minimize the same objective.")
mode = st.sidebar.radio("Mode", ["Live simulation", "Comparative analysis", "Algorithm theory"])
if mode == "Live simulation":
    live()
else:
    set_running(False)
    if mode == "Comparative analysis":
        compare()
    else:
        theory()
