import sys, multiprocessing as mp, pandas as pd
import sim
def job(args):
    try:
        if args[3] == ['deepfix']: return sim.run_fix(*args[:3])
        return sim.run(*args)
    except Exception as e: return [dict(error=repr(e), seed=args[2], scen=args[0])]
if __name__ == "__main__":
    name, n, reps, which, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), sys.argv[5]
    with mp.get_context("spawn").Pool(int(sys.argv[6]) if len(sys.argv) > 6 else 8) as p:
        rows = [r for rr in p.imap_unordered(job, [(name, n, 100 + s, which) for s in range(reps)]) for r in rr]
    pd.DataFrame(rows).to_csv(out, index=False)
