"""Before/after comparison tables (Markdown)."""
import sys, numpy as np, pandas as pd
B, A = "before", "after"
def load(d, f):
    try: x = pd.read_csv(f"{d}/{f}")
    except FileNotFoundError: return None
    if "error" in x: 
        e = x["error"].dropna()
        if len(e): print("ERRORS", d, f, e.unique()[:3], file=sys.stderr)
        x = x[x["error"].isna()]
    return x
def agg(g):
    t = g["truth"].iloc[0]; e = g["est"].dropna(); s = g.loc[e.index, "se"]
    cov = ((e - 1.96*s <= t) & (t <= e + 1.96*s)).mean() if s.notna().any() else np.nan
    return pd.Series(dict(reps=len(e), truth=t, mean=e.mean(), bias=e.mean()-t, mcse=e.std()/np.sqrt(len(e)),
                          emp_sd=e.std(), mean_se=s.mean(), cover=cov, rmse=np.sqrt(((e-t)**2).mean())))
rows = []
for scen, f in [("bin", "bin1000.csv"), ("binaug", "binaug1000.csv"), ("cat", "cat2000.csv")]:
    b, a = load(B, f), load(A, f)
    parts = []
    if b is not None:
        bb = b.copy(); bb["version"] = np.where(bb.est_name.str.startswith("ref"), "ref", "before"); parts.append(bb)
    if a is not None:
        aa = a[~a.est_name.str.startswith("ref")].copy(); aa["version"] = "after"; parts.append(aa)
    d = pd.concat(parts)
    s = d.groupby(["reg", "est_name", "version"]).apply(agg, include_groups=False).reset_index()
    s["scen"] = scen; rows.append(s)
T = pd.concat(rows)
order = {"deep": 0, "linear": 1, "ref_ltmle": 2, "ref_ipw": 3}
vorder = {"before": 0, "after": 1, "ref": 2}
T = T.assign(o1=T.est_name.map(order), o2=T.version.map(vorder)).sort_values(["scen", "reg", "o1", "o2"])
for scen, g in T.groupby("scen", sort=False):
    print(f"\n### {scen}\n")
    print("| reg | estimator | version | truth | mean | bias | MCSE | emp SD | mean SE | cover | RMSE |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in g.iterrows():
        f = lambda v, k=4: "–" if pd.isna(v) else f"{v:+.{k}f}" if False else f"{v:.{k}f}"
        print(f"| {r.reg} | {r.est_name} | {r.version} | {r.truth:.4f} | {r['mean']:.4f} | {r.bias:+.4f} | {r.mcse:.4f} | {r.emp_sd:.4f} | {f(r.mean_se)} | {f(r.cover, 2)} | {r.rmse:.4f} |")
