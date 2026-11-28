# obstacle-marginals

**English** · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [Français](README.fr.md)

Code, numerical checks and offline road-replay scripts for *"When Can a Robot Trust Obstacle Marginals after a New Range Measurement?"*

## Overview

We take as a design setting a perception stack that keeps a joint belief over nearby objects but passes the motion planner only per-object presence marginals, and ask what happens when a new lidar range return arrives. A lidar beam returns the range to the nearest occupied object along the ray, so historical occlusions couple object states even when their priors are independent. Updating the product of the stored marginals can then reach a different corridor go/wait decision at a risk threshold $\tau$ than updating the joint posterior.

The repository contains:

- exact single-beam dependence tests and worst-case risk bounds under first-return range geometry;
- menu-level handoff certificates (structural exposure and two-number convex-hull cutoffs) and exact score-table compilation for fixed arrival sequences;
- exact rational and binary64 variable elimination over object modes and first-return depth accumulators for dense scenes (up to 39 candidate objects);
- offline road replays, packet-size and loopback TCP benchmarks, the dual-lidar origin check, and the scripts that draw every figure in the paper.

## Requirements

Python 3.10 or newer with NumPy, SciPy and Matplotlib. The results were reproduced with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dual-lidar origin check in `planning_lidar/origins.py` reads raw Argoverse 2 `.feather` scans and additionally needs `pyarrow` and `pandas`.

## Checks and figures without external data

These run on a fresh clone:

```sh
# Exact-rational and randomized checks of the propositions, examples and constants
python incidence_and_theory/final_check.py

# Variable elimination and hull cutoffs against brute-force enumeration on random windows
python dense_replay/tests/test_bruteforce.py
python dense_replay/tests/test_signature.py

# Figures 1, 2, 3 and 7
python planning_lidar/plot.py results/figures
python incidence_and_theory/plot_forest_gate.py results/figures/fig2_forest_gate.pdf
python incidence_and_theory/plot_score_hull.py results/figures/fig3_score_hull.pdf
python interaction_figure/three_way.py results/figures
```

## Repository structure

| Directory | Data bundle | Contents |
| --- | --- | --- |
| [`calibrated_forest/`](calibrated_forest/) | `calibrated_forest_data.zip` | KITTI range-law selection, the 32-log Argoverse 2 transfer replay, integer verification of the hull certificates, and Figure 5. |
| [`reachable_domain/`](reachable_domain/) | `reachable_domain_data.zip` | Attainable-score compiler, fixed-sequence exact decision tables and finite counterexample checks. |
| [`deployment_scaling/`](deployment_scaling/) | `deployment_scaling_data.zip` | Repeated versus once-projected readers, loopback TCP wire-cost replay, skipped slots and capped enumeration. |
| [`planning_lidar/`](planning_lidar/) | `planning_lidar_data.zip` | Active-sensing policies, dual-lidar origin re-association, the AV2 scan fetcher, and Figures 1 and 4. |
| [`interaction_figure/`](interaction_figure/) | — | The 48-cell occlusion × range-law × threshold table (`three_way_counts.csv`) and Figure 7. |
| [`prospective/`](prospective/) | `prospective_data.zip` | Disagreement counts, arrival completeness, certificate coverage and terminal vehicle-box occupancy on the 64-log confirmation cohort. |
| [`incidence_and_theory/`](incidence_and_theory/) | `prospective_data.zip` (for `significance.py` and Figure 6) | Proposition checks, log-level incidence and threshold sweeps, and Figures 2, 3 and 6. |
| [`budget_elimination/`](budget_elimination/) | `budget_elimination_data.zip` | Range-law sensitivity, single-probe information budgets, depth-order analysis, first-return elimination and the 38-candidate window. |
| [`dense_replay/`](dense_replay/) | `dense_replay_data.zip` | Exact variable elimination, hull certificates, reachable support counts and 20 m route impact on the 288 all-candidate windows. |

## Reproducing the road replays

The derived inputs are distributed as seven data-only archives attached to release [`v1.0`](https://github.com/Viakaze/obstacle-marginals/releases/tag/v1.0). Each archive unpacks into `data/<module>/` and contains a `DATA_LICENSE.txt` that lists its files and source licence. Download the archives you need, extract them into `data/`, and give every command a new output path:

```sh
python calibrated_forest/replay.py data/calibrated_forest results/calibrated_forest
python reachable_domain/replay.py data/reachable_domain results/reachable_domain
# Add --skip-tcp to omit loopback timing
python deployment_scaling/replay.py data/deployment_scaling results/deployment_scaling
python planning_lidar/plot.py results/figures --scene data/planning_lidar/scene.json
python prospective/recount.py data/prospective results/prospective.json
python incidence_and_theory/plot_prospective_case.py data/prospective results/figures/fig6_prospective_case.pdf
python budget_elimination/replay.py data/budget_elimination results/budget_elimination
python dense_replay/replay.py data/dense_replay results/dense_replay --workers 4
```

Further analyses on the same bundles:

```sh
# One-look active-sensing policies on the 32-log cohort
python planning_lidar/policy.py data/planning_lidar data/planning_lidar/fitted_prefixes.jsonl.gz results/policy

# Log-level incidence and threshold sweeps on the 64-log cohort
python incidence_and_theory/significance.py data/prospective/prefixes data/prospective/geometry results/significance data/prospective/box_labels.json

# Integer verification of all 1,358 supporting-line inequalities and fitted-law actions on the 64-log cohort
python calibrated_forest/verify_primary.py data/prospective data/prospective/prefixes results/prospective_integer
```

The dual-lidar origin check starts from the original Argoverse 2 scans (requires `pyarrow` and `pandas`):

```sh
python planning_lidar/fetch_scans.py data/planning_lidar data/av2_raw
python planning_lidar/origins.py data/planning_lidar data/av2_raw results/two_lidar
```

## Datasets

The repository holds source code, the model configuration (`calibrated_forest/design.json`) and one table of summary counts (`interaction_figure/three_way_counts.csv`); it contains no sensor scans. The release bundles are derived from the following datasets and keep their non-commercial share-alike licences:

- **Argoverse 2 Sensor Dataset** — © 2018–2022 Argo AI, LLC, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ([dataset](https://argoverse.github.io/user-guide/datasets/sensor.html), [terms](https://argoverse.github.io/user-guide/terms_and_conditions.html)).
- **KITTI Tracking Benchmark** — [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) ([benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)).

## License

The source code is released under the [MIT License](LICENSE). The release data bundles remain subject to the licences of their source datasets.
