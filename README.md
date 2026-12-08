# Social Impact Opinion Dynamics on Complex Networks

A modular, and reproducible Python implementation of the **Social Impact Model** of opinion dynamics on complex networks, supporting both classical discrete opinions ($\{-1, +1\}$) and continuous hyperbolic-tangent updates ($[-1, +1]$).

---

## Overview & Mathematical Model

Based on Bibb Latané's *Social Impact Theory* and its formalization by Nowak, Szamrej & Latané (1990) and Lewenstein, Nowak & Latané (1992), each agent $i \in \{1, \dots, N\}$ holds an opinion $x_i \in [-1, +1]$ and two non-negative individual traits:

* **Persuasiveness (pressure)** $p_j \ge 0$: strength with which agent $j$ influences opposing neighbors.
* **Supportiveness (support)** $s_j \ge 0$: strength with which agent $j$ reinforces like-minded neighbors.

Influence decays with the shortest-path graph distance $d_{ij}$ up to a cutoff $d_{\max}$:

$$w_{ij} = \begin{cases} d_{ij}^{-\alpha} & \text{if } 1 \le d_{ij} \le d_{\max}, \\ 0 & \text{otherwise.} \end{cases}$$

At each asynchronous update step, a randomly chosen agent $i$ experiences the effective local field

$$F_i = \frac{1}{2} x_i \sum_{j \neq i} w_{ij} (p_j - s_j) - \frac{1}{2} \sum_{j \neq i} w_{ij} (p_j + s_j) x_j - \gamma_{\text{self}} s_i x_i + h_i,$$

where $\gamma_{\text{self}} \ge 0$ controls self-reinforcement and $h_i \sim \mathcal{U}(-p_{\text{noise}}, p_{\text{noise}})$ represents additive social noise. The opinion updates according to

$$x_i(t + 1) = \begin{cases} -\operatorname{sign}(F_i) & \text{for } \beta = \infty \text{ (classical discrete model)}, \\ -\tanh(\beta F_i) & \text{for } 0 \lt \beta \lt \infty \text{ (continuous opinion regime)}. \end{cases}$$

---

## Repository Structure

```text
opinion-dynamics/
├── pyproject.toml                  # Package metadata and dependencies
├── README.md
├── data/
│   └── facebook_graph.txt          # Empirical SNAP Facebook ego-network (N=4039, E=88234)
├── src/
│   └── opinion_dynamics/
│       ├── __init__.py             # Public package API
│       ├── graphs.py               # Network generators (ER, Watts-Strogatz, BA) & edge-list loader
│       ├── model.py                # ModelConfig & SocialImpactModel core dynamics
│       ├── observables.py          # Global magnetization m(t) & spatial correlation C(d)
│       └── simulation.py           # Single-trajectory & parallel ensemble runners
├── scripts/
│   └── run_facebook.py             # CLI experiment script for the Facebook network
├── notebooks/
│   └── evaluate_facebook.ipynb     # Visualization & analysis notebook
└── tests/                          # Unit test suite (pytest)
```

---

## Installation

Clone the repository and install the package in editable mode inside a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev,notebook]"
```

Run the unit test suite to verify the installation:

```bash
pytest -v
```

---

## Quickstart

### 1. Python API

```python
import numpy as np
from opinion_dynamics import ModelConfig, run_ensemble, small_world_graph

config = ModelConfig(
    n_agents=200,
    alpha=2.0,
    beta=np.inf,        # Use finite beta (e.g., 1.5) for continuous opinions
    p_noise=0.05,
    distance_cutoff=6,
    self_support=1.0,
)

ensemble = run_ensemble(
    config=config,
    graph_fn=small_world_graph,
    graph_kwargs={"k": 6, "beta": 0.15},
    n_runs=20,
    max_steps=5_000,
    measure_every=200,
    stop_on_consensus=True,
    n_processes=4,
    seed=42,            # Deterministic SeedSequence spawning across workers
)

print(f"Consensus rate: {ensemble.consensus_rate:.2%}")
print(f"Mean stop step: {ensemble.stop_times.mean():.1f}")
```

### 2. Case Study: Echo Chambers on the Facebook Ego-Network

Running the continuous model near the critical coupling threshold ($\alpha = 2.0, \beta = 0.08, \gamma_{\text{self}} = 12.0, p_{\text{noise}} = 0.4$) produces coexisting opinion clusters (echo chambers) alongside a continuous spectrum of opinions:

```bash
python scripts/run_facebook.py \
    --sweeps 35 \
    --distance-cutoff 1 \
    --alpha 2.0 \
    --beta 0.08 \
    --self-support 12.0 \
    --p-noise 0.4 \
    --seed 42
```

Open `notebooks/evaluate_facebook.ipynb` to reproduce the diagnostic figures.

* **Coexistence instead of full consensus:** Global magnetization converges to $m \approx -0.25$ as opposing communities stabilize each other across sparse bridge edges.
* **Degree-driven polarization:** Low-degree peripheral nodes ($k_i \lt 10$) remain near neutral ($x_i \approx 0$), whereas high-degree hubs ($k_i \gt 30$) bifurcate sharply toward $\pm 1$.

---

## References

1. Latané, B. (1981). *The psychology of social impact*. American Psychologist, 36(4), 343–356.
2. Nowak, A., Szamrej, J., & Latané, B. (1990). *From private attitude to public opinion: A dynamic theory of social impact*. Psychological Review, 97(3), 362–376.
3. Lewenstein, M., Nowak, A., & Latané, B. (1992). *Statistical mechanics of social impact*. Physical Review A, 45(2), 703–716.
