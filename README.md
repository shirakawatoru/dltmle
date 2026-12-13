<div align="center">

<img src="dltmle_logo.png" width="800"/>

[![Python: 3.10+](https://img.shields.io/badge/python-3.10+-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
</div>

**Deep LTMLE** is a Python module for etstimating the mean countefactual outcomes under dynamic interventions identified through g-formula.

**Authors:** [Toru Shirakawa](https://github.com/shirakawatoru), [Sky Qiu](https://github.com/tq21), [Yulun Wu](https://github.com/yulun-rayn), [Yuxun Li](https://github.com/yuxuanliii), [Mark van der
Laan](https://vanderlaan-lab.org/)


## Install

Requires Python 3.10+. Dependencies: numpy, pandas, scipy, torch (>= 2.0),
optuna, tqdm. No upper bounds are pinned.

### Users (pip)

Install from the `main` branch on GitHub into any virtualenv / conda env
(this is also what the R wrapper does through reticulate):

```bash
pip install "dltmle @ git+https://github.com/shirakawatoru/dltmle.git"
```

Optional extras:

| extra     | adds      | needed for                                                       |
|-----------|-----------|------------------------------------------------------------------|
| `parquet` | `pyarrow` | reading Parquet in `estimate_file` / `read_table` / the CLI      |
| `test`    | `pytest`  | running the test suite (`pytest tests/`) from a source checkout   |

```bash
pip install "dltmle[parquet] @ git+https://github.com/shirakawatoru/dltmle.git"
```

To install a specific branch, tag or commit, append `@<ref>` to the URL
(e.g. `...dltmle.git@v0.1.0`).

**GPU / CUDA:** pip will otherwise pull the default `torch` wheel from PyPI
(CPU-only on macOS / aarch64; a bundled-CUDA build on x86-64 Linux that may not
match your driver). If you need a particular CUDA build, install torch
**first** following <https://pytorch.org/get-started/locally/>, e.g.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install "dltmle @ git+https://github.com/shirakawatoru/dltmle.git"
```

dltmle accepts any torch >= 2.0, so the already-installed torch is kept.

### Developers (uv)

The development environment is managed with [uv](https://docs.astral.sh/uv/)
and pinned by `uv.lock`:

```bash
git clone https://github.com/shirakawatoru/dltmle.git
cd dltmle
uv sync                          # .venv with dltmle (editable) + dev group (pytest, pyarrow)
uv run pytest tests/             # unit + integration tests (~2 min on CPU)
uv run pytest tests/ --runslow   # also the slow repeated-simulation coverage tests
```

After changing dependencies in `pyproject.toml`, run `uv lock` and commit
`uv.lock`. Without uv, `pip install -e ".[parquet,test]"` gives an equivalent
(unpinned) environment.

## Issues

If you encounter any bugs or have any specific feature requests, please [file an issue](https://github.com/shirakawatoru/dltmle/issues).


## Quick start

`dltmle.estimate` takes panel arrays and one or more interventions and returns a
`DLTMLEResult` with psi(t) = P(Y_t = 1) under each intervention, its SE / CI and
the influence curve per subject.

```python
import dltmle
import numpy as np

# W (n, p_W), L (n, tau, p_L), A / C / Y (n, tau, 1); binary treatment here
W, L, A, C, Y = dltmle.example_dgp(np.random.default_rng(0), 1000, 5)

hparams = {               # unspecified keys use dltmle.DEFAULT_HPARAMS
    "dim_model": 16,      # transformer width
    "num_layers": 1,
    "nhead": 2,
    "dropout": 0.0,
    "learning_rate": 1e-3,
    "max_epochs": 20,
    "batch_size": 128,
}

res = dltmle.estimate(
    W, L, A, C, Y,
    intervention={"a0": 0, "a1": 1},   # always untreated / always treated
    hparams=hparams, seed=0, device="cpu",
)
print(res)                             # psi, SE, 95% CI per intervention
print(res.contrasts("a0"))             # risk difference and ratio vs. a0

ate = res.ral("a1") - res.ral("a0")    # delta-method arithmetic on RALEstimate
print("ATE (risk difference)", ate)
```

- `estimator="linear"` fits a pooled logistic-regression LTMLE instead of the transformer
  (fast; useful as a baseline).
- Deep-model hyperparameters (defaults in `dltmle.DEFAULT_HPARAMS`): `dim_model`,
  `num_layers`, `nhead`, `dim_feedforward` (default 4 × `dim_model`), `dropout`,
  `learning_rate`, `alpha` / `beta` (weights of the g^A / g^C losses), `ema_decay`
  (target-Q network), `max_epochs`, `batch_size`, `warmup_ratio`, `max_weight`
  (clip of the cumulative IPW weight), `init_bias`. Unknown keys are ignored with a
  warning; the pre-0.1 names `dim_emb`, `dim_emb_time`, `dim_emb_type` and
  `hidden_size` were replaced by `dim_model` and `dim_feedforward`.

### Hyperparameter search

`dltmle.tune` runs an Optuna search over candidate values and returns the best
combination, which can be passed to `estimate`. The candidates must include
`learning_rate`, `max_epochs` and `batch_size`; use more trials (default 100) and
epochs in practice.

```python
candidates = {
    "dim_model": [16, 32],
    "num_layers": [1, 2],
    "nhead": [2, 4],
    "dropout": [0.0, 0.1],
    "learning_rate": [1e-3, 5e-4],
    "ema_decay": [0.95, 0.99],
    "max_epochs": [10],
    "batch_size": [128],
}
best = dltmle.tune(0, candidates, W, L, A, C, Y, n_trials=4, log_hparams=False)
res = dltmle.estimate(W, L, A, C, Y, intervention={"a0": 0, "a1": 1},
                      hparams=best, seed=0, device="cpu")
```

### Legacy API

`dltmle.fit(rng_seed, hparams, W, L, A, C, Y, a)` (and `fit_linear`) from earlier
versions still work and return one `RALEstimate` per intervention:

```python
psi_0 = dltmle.fit(0, hparams, W, L, A, C, Y, np.zeros_like(A), device="cpu", verbose=False)
psi_1 = dltmle.fit(0, hparams, W, L, A, C, Y, np.ones_like(A), device="cpu", verbose=False)
print("ATE", psi_1 - psi_0, "risk ratio", psi_1 / psi_0)
```

## Categorical treatment / censoring and the long-format API

Treatments may have J classes and censoring K categories (0 = not censored,
1..K-1 = censoring reasons); all censoring is prevented under the intervention.
Interventions can be static, dynamic (a function of the observed history) or
stochastic (class probabilities).

```python
import dltmle
import numpy as np

W, L, A, C, Y = dltmle.example_dgp_categorical(np.random.default_rng(0), 2000, 4,
                                               n_treatment=3, n_censoring=3)
res = dltmle.estimate(
    W, L, A, C, Y,
    intervention={
        "always_0": 0,
        "always_2": dltmle.Static(2),
        "dynamic": dltmle.Dynamic(lambda W, L, A: np.where(L[..., 0] > 0, 2, 1)),
        "random": dltmle.Stochastic([0.2, 0.3, 0.5]),
    },
    eval_times="all", seed=0, device="cpu",
)
print(res)                          # psi(t) = P(Y_t = 1), SE, 95% CI per regime / time
print(res.contrasts("always_0"))    # risk differences / ratios
res.to_json("result.json")          # estimates, IC per id, diagnostics, hparams, seed, version
```

Long-format (person-time) data, e.g. from R / stremr:

```python
res = dltmle.estimate_long(
    df, id_col="ID", time_col="t", outcome_col="Y.tplus1", treatment_col="drug",
    censoring_cols=["C_death", "C_admin"], static_cols=["age"], dynamic_cols=["hba1c"],
    censoring_timing="before_treatment",   # stremr orders C(t) before A(t)
    intervention={"SU": "SU", "SGLT2i": "SGLT2i"},
)
```

Command line (Parquet / CSV in, JSON / CSV out):

```bash
python -m dltmle estimate --input data.parquet --id-col ID --time-col t \
    --outcome-col Y --treatment-col drug --censoring-cols C \
    --static-cols age --dynamic-cols hba1c \
    --intervention SU=static:SU --intervention SGLT2i=static:SGLT2i \
    --seed 1 --device cpu --deterministic --output result.json --estimates-csv est.csv
```

See [`docs/design-categorical-api.md`](docs/design-categorical-api.md) for the design notes.

## Citation

```bibtex
@inproceedings{shirakawa_2024_dltmle,
    title={Targeted Minimum Loss-Based Estimation with Temporal-Difference Heterogeneous Transformer},
    author={Shirakawa, Toru and Yi, Li and Yulun, Wu and Sky, Qiu and Yuxuan, Li and Mingduo, Zhao and Hiroyasu, Iso and Mark, van der Laan},
    booktitle={International Conference on Machine Learning (ICML)},
    year={2024}
}
```

## License

© 2024 [Toru Shirakawa](https://github.com/shirakawatoru), [Sky Qiu](https://github.com/tq21), [Yulun Wu](https://github.com/yulun-rayn), [Yuxun Li](https://github.com/yuxuanliii), [Mark van der
Laan](https://vanderlaan-lab.org/)

The contents of this repository are distributed under the MIT license.
See file `LICENSE` for details.

## History
- 0.1.0
    - Categorical treatment (J classes, multinomial g^A) and categorical censoring (K categories, cause-specific g^C)
    - Static / dynamic / stochastic interventions for categorical treatments (`dltmle.Static`, `Dynamic`, `Stochastic`)
    - Stable high-level API `dltmle.estimate`, `estimate_long`, `estimate_file` returning `DLTMLEResult`
      (per-time psi, SE, CI, IC per id, diagnostics, hparams, seed, version)
    - CLI `python -m dltmle estimate ...`
    - `device`, `deterministic`, `censoring_timing` options; multiple regimes / evaluation times with a shared G model
    - IC is centred at the full-sample estimate (was: per-batch mean)
- 0.0.12
    - Implement stochastic intervension
    - Implement target Q head with a hyperparameter `ema_decay`
    - Change state representation for $G$ by FiLM: $Z(W,L_{1:t},A_{1:t})=f(W,L_{1:t},A_{1:t-1})\odot\sigma(A_t)+\mu(A_t)$ with a Transforer $f$ and linear modules $\sigma$ and $\mu$.
    - Implement cosine LR schduler

