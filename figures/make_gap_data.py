"""Gap data for every non-empty L inside a prime set (default 2,3,5,7,11: 31 sets).

    python3 make_gap_data.py [--ells 2,3,5,7,11] [--data ../data] [--out ../data]

Sources, all under --data:
  spectra/meta.json + spectra/eig.bin   full spectra (every stored prime p <= 531457; any l <= 31)   -> source 'dense'
  edge/*/edge.json                      Lanczos extremes, one folder for each harvested prime set   -> source 'lanczos'
An edge file is used for L when all primes of L are among its 'ells'. If a prime p occurs twice the dense row wins.

Writes gap_data_all.csv with one row per (L, p):
  L (e.g. 2-3-11), r, p, lambda_max, lambda_min, eta_minus_gL = 2 b_L - max(|lambda_max|, |lambda_min|), source
"""
import argparse, csv, glob, itertools, json, math, os
import numpy as np

def main(ells, viz, out):
    m = json.load(open(os.path.join(viz, "spectra", "meta.json"))); EL = m["ells"]
    X = np.fromfile(os.path.join(viz, "spectra", "eig.bin"), "<f4").reshape(-1, len(EL)).astype(float)
    edges = []
    for f in sorted(glob.glob(os.path.join(viz, "edge", "*", "edge.json"))):
        if os.path.exists(f): edges.append(json.load(open(f)))
    rows = []
    for r in range(1, len(ells) + 1):
        for L in itertools.combinations(ells, r):
            b = sum(math.sqrt(l) for l in L); got = {}
            for E in edges:
                if all(l in E["ells"] for l in L):
                    mask = sum(1 << E["ells"].index(l) for l in L)
                    for i, p in enumerate(E["primes"]):
                        if p not in L: got[p] = (E["max"][i][mask - 1], E["min"][i][mask - 1], "lanczos")
            cols = [EL.index(l) for l in L]; w = np.array([math.sqrt(l) for l in L])
            for i, p in enumerate(m["primes"]):
                if p in L: continue
                ev = X[m["offsets"][i]:m["offsets"][i] + m["dims"][i]][:, cols] @ w
                got[p] = (float(ev.max()), float(ev.min()), "dense")
            for p in sorted(got):
                mx, mn, src = got[p]
                rows.append(("-".join(map(str, L)), r, p, "%.8f" % mx, "%.8f" % mn, "%.8g" % (2 * b - max(abs(mx), abs(mn))), src))
    with open(os.path.join(out, "gap_data_all.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["L", "r", "p", "lambda_max", "lambda_min", "eta_minus_gL", "source"]); w.writerows(rows)
    print("wrote gap_data_all.csv:", len(rows), "rows,", len({r[0] for r in rows}), "sets")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--ells", default="2,3,5,7,11"); ap.add_argument("--data", dest="viz", default=os.path.join(here, "..", "data")); ap.add_argument("--out", default=os.path.join(here, "..", "data"))
    a = ap.parse_args(); main(sorted(int(v) for v in a.ells.split(",")), a.viz, a.out)
