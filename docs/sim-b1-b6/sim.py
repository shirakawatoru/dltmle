import sys, time, json, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
import dltmle
from dltmle import Static, Dynamic, Stochastic
from dltmle.intervention import resolve_intervention
import refltmle as ref

TRUTH = json.load(open("truth.json")) if __import__("os").path.exists("truth.json") else {}

def dyn_dgp(t, W, Lh, Ah): return np.where(Lh[:, 0] > 0, 2, 0)
def dyn_est(W, L, A): return np.repeat(np.where(L[:, 0, 0] > 0, 2, 0)[:, None], L.shape[1], 1)
STO = [0.2, 0.3, 0.5]

SCEN = {
  "bin":  dict(kind="bin", tau=5, regs={"a1": 1, "a0": 0}),
  "binaug": dict(kind="binaug", tau=5, regs={"a1": 1, "a0": 0}),
  "cat":  dict(kind="cat", tau=3, regs={"s0": 0, "s2": 2, "dyn": "dyn", "sto": "sto"}),
}

def make_data(sc, n, seed):
    rng = np.random.default_rng(seed)
    if sc["kind"] == "bin":
        return dltmle.example_dgp(rng, n, sc["tau"])
    if sc["kind"] == "binaug":
        # same DGP; L augmented with [I(t=0), W*I(t=0), L*I(t=0)] so that pooled
        # logistic g (linear estimator and reference) is correctly specified
        W, L, A, C, Y = dltmle.example_dgp(rng, n, sc["tau"])
        I0 = np.zeros_like(L); I0[:, 0] = 1
        L = np.concatenate([L, I0, W[:, None, :] * I0, L * I0], -1)
        return W, L, A, C, Y
    return dltmle.example_dgp_categorical(rng, n, sc["tau"])

def spec(r):
    return {"dyn": Dynamic(dyn_est), "sto": Stochastic(STO)}.get(r, r)

def truth(name):
    sc = SCEN[name]; out = {}
    for k, r in sc["regs"].items():
        if sc["kind"] in ("bin", "binaug"):
            Y = dltmle.example_dgp(np.random.default_rng(1000 + r), 2_000_000, sc["tau"], a_cf=float(r))[4]
        else:
            reg = {"dyn": dyn_dgp, "sto": STO}.get(r, r)
            Y = dltmle.example_dgp_categorical(np.random.default_rng(2000), 2_000_000, sc["tau"], regime=reg)[4]
        out[k] = float(Y[:, -1].mean())
    return out

DEEP = {"dim_model": 16, "num_layers": 1, "nhead": 2, "dropout": 0.0, "learning_rate": 1e-3,
        "max_epochs": 50, "batch_size": 128}

def run(name, n, seed, which):
    sc = SCEN[name]
    W, L, A, C, Y = make_data(sc, n, seed)
    J = 3 if sc["kind"] == "cat" else 2
    K = 3 if sc["kind"] == "cat" else 2
    rows = []
    regs = {k: spec(r) for k, r in sc["regs"].items()}
    if "ref" in which:
        pA, pC = ref.fit_g(W, L, A[..., 0], C[..., 0], Y[..., 0], J, K)
        for k, s in regs.items():
            gs = resolve_intervention(s, W, L, A, J)
            est, ic, ipw = ref.ltmle(W, L, A[..., 0], C[..., 0], Y[..., 0], gs, pA, pC)
            se = np.sqrt((ic ** 2).mean() / n)
            rows.append(dict(est_name="ref_ltmle", reg=k, est=est, se=se))
            rows.append(dict(est_name="ref_ipw", reg=k, est=ipw, se=np.nan))
    for estname, hp in (("linear", {}), ("deep", DEEP)):
        if estname not in which: continue
        t0 = time.time()
        r = dltmle.estimate(W, L, A, C, Y, regs, estimator="linear" if estname == "linear" else "dltmle",
                            hparams=hp, seed=seed, device="cpu", n_treatment=J, n_censoring=K)
        for k in regs:
            rr = r.ral(k)
            jd = [j for j in r.diagnostics["jobs"] if j["intervention"] == k][0]
            rows.append(dict(est_name=estname, reg=k, est=rr.est, se=rr.se, secs=time.time() - t0,
                             eps=jd["targeting"]["eps_total"], conv=jd["targeting"]["converged"],
                             pnic_se=jd["targeting"]["pnic_over_se"]))
    for rw in rows:
        rw.update(scen=name, n=n, seed=seed, truth=TRUTH.get(name, {}).get(rw["reg"], np.nan))
    return rows

if __name__ == "__main__":
    if sys.argv[1] == "truth":
        json.dump({k: truth(k) for k in SCEN}, open("truth.json", "w"), indent=1)
        print(open("truth.json").read())

# ---- variant: evaluate Q at observed A with the *target* head in eval mode
#      (makes Q_t and V_t come from the same function; proposed fix for bug #1)
from dltmle.model.q_model import QModel as _QM
_orig_fwd = _QM.forward
def _fwd_fix(self, W, L, A):
    lq, lv = _orig_fwd(self, W, L, A)
    if not self.training:
        lq = lv.gather(-1, A.long())
    return lq, lv
def run_fix(name, n, seed):
    _QM.forward = _fwd_fix
    try:
        rows = [r for r in run(name, n, seed, ["deep"])]
    finally:
        _QM.forward = _orig_fwd
    for r in rows: r["est_name"] = "deepfix"
    return rows
