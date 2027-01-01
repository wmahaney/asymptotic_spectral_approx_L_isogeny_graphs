"""Exponent figure for the paper's example on spectral gap decay (number TBD), from data/gap_data_all.csv
(written by make_gap_data.py).

    python3 make_gap_figures.py [--data ../data] [--out .] [--pmin 1e4] [--pmax 3.1e7] [--extra]

Default output: fig_gap_exponent_all (the figure in the paper) and data/gap_exponents_all.csv.
With --extra also the two rescaled figures fig_gap_scaled and fig_gap_collapse, which are not in the paper.

For each L with r primes put  y_L(p) = (eta(G_p(L)) - g_L) * p^(2/(3r)).  If eta - g_L ~ C_L p^(-2/(3r)) then y_L is a
level band at height C_L. All vertical axes are linear; p is on a logarithmic axis.

  fig_gap_scaled.pdf     one panel for each of L_1..L_7 = {2},{3},{5},{2,3},{2,5},{3,5},{2,3,5}: y_L(p) and its median over p >= pmin;
                         eighth panel: fitted slope against r for every L with at least 60 primes p >= pmin, and the curve -2/(3r)
  fig_gap_collapse.pdf   one panel for each r: y_L(p) / C_L for every L with r primes in the data (C_L = that median); level band at 1
  fig_gap_exponent_all.pdf  slope of ln(eta - g_L) against ln(p) over p >= pmin for every L, with its standard error, against -2/(3r)
  gap_exponents_all.csv  the numbers behind the last figure, the constants C_L, and how far the data of each L reach
"""
import argparse, csv, math, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RCOL = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#8e5bd0", 5: "#555555"}
SEVEN = ["2", "3", "5", None, "2-3", "2-5", "3-5", "2-3-5"]
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6})

def name(k): return r"\{%s\}" % k.replace("-", ",")

def thin(P, per_decade=30, upto=3000):
    keep, last = [], -1.0
    for p in P:
        lp = math.log10(p); ok = p > upto or lp - last >= 1.0 / per_decade
        keep.append(ok)
        if ok: last = lp
    return np.array(keep)

def load(data, pmin, pmax=float("inf"), common=False):
    """common=True keeps only the primes present for every set L, so all sets use identical primes."""
    rows = defaultdict(list)
    with open(os.path.join(data, "gap_data_all.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if int(r["p"]) <= pmax: rows[r["L"]].append((int(r["p"]), float(r["eta_minus_gL"])))
    if common:
        keep = set.intersection(*({p for p, _ in v} for v in rows.values()))
        rows = {k: [(p, y) for p, y in v if p in keep] for k, v in rows.items()}
    D = {}
    for k, v in rows.items():
        a = np.array(sorted(v)); P, Y = a[:, 0], a[:, 1]; r = k.count("-") + 1; a0 = -2.0 / (3 * r)
        m = P >= pmin; S = Y * P ** (-a0)
        slope, se = float("nan"), float("nan")
        if m.sum() >= 5:
            lp, ly = np.log(P[m]), np.log(Y[m]); A = np.vstack([lp, np.ones_like(lp)]).T
            coef, res = np.linalg.lstsq(A, ly, rcond=None)[:2]; slope = float(coef[0])
            se = float(np.sqrt(res[0] / (m.sum() - 2) / np.sum((lp - lp.mean()) ** 2)))
        D[k] = dict(P=P, Y=Y, S=S, r=r, a0=a0, C=float(np.median(S[m])) if m.any() else float("nan"), slope=slope, se=se, n=int(m.sum()), pmax=int(P.max()))
    return D

def save(fig, out, nm):
    for ext in ("pdf", "png"): fig.savefig(os.path.join(out, nm + "." + ext), dpi=300)
    plt.close(fig)

def exponent_panel(D, ax, nmin):
    """Fitted slope against r for every L with at least nmin primes p >= pmin, and the curve -2/(3r)."""
    ks = [k for k, d in D.items() if d["n"] >= nmin]; rmax = max(D[k]["r"] for k in ks)
    rr = np.linspace(0.8, rmax + 0.25, 200); ax.plot(rr, -2 / (3 * rr), color="#222", lw=1.0)
    rng = np.random.default_rng(1)
    for k in sorted(ks):
        d = D[k]; ax.errorbar(d["r"] + rng.uniform(-.12, .12), d["slope"], yerr=d["se"], fmt="o", ms=2.6, color=RCOL[d["r"]], mew=0, elinewidth=0.8, capsize=0)
    ax.set_xticks(range(1, rmax + 1)); ax.tick_params(labelsize=7.5, labelbottom=True)
    ax.set_title(r"fitted exponents", fontsize=8); ax.set_xlabel("$r$", labelpad=1)

def fig_scaled(D, out, pmin, nmin=60):
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.3))
    for i, (ax, k) in enumerate(zip(axs.ravel(), SEVEN)):
        if k is None: exponent_panel(D, ax, nmin); continue
        d = D[k]; t = thin(d["P"])
        ax.plot(d["P"][t], d["S"][t], "o", ms=2.2, mew=0, color=RCOL[d["r"]], alpha=0.6)
        ax.axhline(d["C"], color="#222", lw=1.0); ax.axvline(pmin, color="#999", lw=0.7, ls=":")
        ax.set_ylim(0, 3.2 * d["C"]); ax.set_xscale("log"); ax.set_xticks([1e2, 1e4, 1e6, 1e8]); ax.tick_params(labelsize=7.5)
        ax.set_title(r"$L_%d=%s$" % (i + 1 if i < 3 else i, name(k)), fontsize=8)
    for ax in axs[1]: ax.set_xlabel("$p$ (log scale)")
    for ax in axs[0, :3]: ax.tick_params(labelbottom=False)
    for ax in axs[:, 0]: ax.set_ylabel(r"$(\eta(G_p(L)) - g_L)\,p^{2/(3r)}$", fontsize=8)
    fig.tight_layout(w_pad=0.5, h_pad=0.8); save(fig, out, "fig_gap_scaled")

def fig_collapse(D, out, pmin):
    rs = sorted({d["r"] for d in D.values()})
    fig, axs = plt.subplots(1, len(rs), figsize=(7.2, 2.2), sharey=True)
    for ax, r in zip(np.atleast_1d(axs), rs):
        ks = [k for k, d in D.items() if d["r"] == r and d["n"] >= 5]
        for k in ks:
            d = D[k]; t = thin(d["P"]); ax.plot(d["P"][t], d["S"][t] / d["C"], "o", ms=1.6, mew=0, color=RCOL[r], alpha=0.4)
        ax.axhline(1, color="#222", lw=1.0); ax.axvline(pmin, color="#999", lw=0.7, ls=":")
        ax.set_ylim(0, 3.5); ax.set_xscale("log"); ax.set_xticks([1e2, 1e4, 1e6, 1e8]); ax.tick_params(labelsize=7.5)
        ax.set_title(r"$r=%d$ (%d sets)" % (r, len(ks)), fontsize=8); ax.set_xlabel("$p$ (log scale)", fontsize=8)
    np.atleast_1d(axs)[0].set_ylabel(r"$(\eta(G_p(L)) - g_L)\,p^{2/(3r)} / C_L$", fontsize=8)
    fig.tight_layout(w_pad=0.5); save(fig, out, "fig_gap_collapse")

def fig_exponent(D, out):
    fig, ax = plt.subplots(figsize=(3.6, 2.8)); rmax = max(d["r"] for d in D.values())
    rr = np.linspace(0.85, rmax + 0.2, 200); ax.plot(rr, -2 / (3 * rr), color="#777", lw=1, ls="--", label=r"$-2/(3r)$")
    rng = np.random.default_rng(1)
    for k, d in sorted(D.items()):
        if d["n"] >= 5: ax.errorbar(d["r"] + rng.uniform(-.12, .12), d["slope"], yerr=d["se"], fmt="o", ms=3.5, color=RCOL[d["r"]], mew=0, elinewidth=1, capsize=0)
    ax.plot([], [], "o", ms=3.5, color="#555", mew=0, label="fitted exponent, one per $L$")
    ax.set_xticks(range(1, rmax + 1)); ax.set_xlabel("$r$ (number of primes in $L$)")
    ax.set_ylabel(r"exponent $\alpha$ in $\eta(G_p(L))-g_L\approx Cp^{\alpha}$", fontsize=8); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); save(fig, out, "fig_gap_exponent_all")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", default=os.path.join(here, "..", "data")); ap.add_argument("--out", default=here); ap.add_argument("--pmin", type=float, default=1e4)
    ap.add_argument("--pmax", type=float, default=3.1e7, help="drop primes above this; 3.1e7 is the range every set has")
    ap.add_argument("--extra", action="store_true", help="also draw the rescaled figures fig_gap_scaled and fig_gap_collapse (not in the paper)")
    a = ap.parse_args(); D = load(a.data, a.pmin, a.pmax)
    if a.extra: fig_scaled(D, a.out, a.pmin); fig_collapse(D, a.out, a.pmin)
    fig_exponent(D, a.out)
    with open(os.path.join(a.data, "gap_exponents_all.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["L", "r", "fitted_exponent", "std_error", "predicted_-2/(3r)", "C_L_median", "points_p>=pmin", "largest_p"])
        for k, d in sorted(D.items(), key=lambda kv: (kv[1]["r"], [int(x) for x in kv[0].split("-")])):
            w.writerow([k, d["r"], "%.4f" % d["slope"], "%.4f" % d["se"], "%.4f" % d["a0"], "%.4g" % d["C"], d["n"], d["pmax"]])
    print("wrote fig_gap_exponent_all (.pdf, .png) and gap_exponents_all.csv" + (", and fig_gap_scaled, fig_gap_collapse" if a.extra else ""))
