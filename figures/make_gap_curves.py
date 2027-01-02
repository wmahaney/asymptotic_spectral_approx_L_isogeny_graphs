"""Unscaled figures for the paper's example on spectral gap decay (Example 9.2): the excess eta(G_p(L)) - g_L itself, one panel for each L.

Reads gap_data_all.csv (written by make_gap_data.py). For each L with r primes:
  curve   C_L p^(-2/(3r)) (C_L is gamma_L in the paper), with C_L = median of (eta - g_L) p^(2/(3r)) over the primes p >= pmin (the exponent is not fitted);
  fit     dashed: least-squares line of ln(eta - g_L) against ln p over p >= pmin (slope alpha, constant free);
  band    [q10, q90] * p^(-2/(3r)), where q10 and q90 are the 10% and 90% quantiles of (eta - g_L) p^(2/(3r)) over p >= pmin,
          so by construction 80% of the primes p >= pmin lie inside.
Each panel: the points (p, eta - g_L), the curve and the band. Both axes are logarithmic and labelled "(log scale)", so the
curve is a straight line of slope -2/(3r) (predicted alpha in black, fitted alpha in red); --linear gives linear vertical axes (files *_linear).

  fig_gap_curves_chain.pdf the nested sets {2},{2,3},{2,3,5},{2,3,5,7},{2,3,5,7,11} in one row (Figure 1)
  fig_gap_curves_all.pdf   every non-empty subset of the primes in the data (Figure A.1)
  fig_gap_curves_all_share.pdf only with --share: the 31 sets and a last panel with the share of primes inside the band in each decade of p (not in the paper)
  fig_gap_curves.pdf       only with --extra: L_1..L_7 = {2},{3},{5},{2,3},{2,5},{3,5},{2,3,5} (not in the paper)

    python3 make_gap_curves.py [--data ../data] [--out .] [--pmin 1e4] [--xmin 1e2] [--pmax 3.1e7] [--linear] [--share] [--extra] [--all-primes]
"""
import argparse, math, os
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42        # TrueType fonts in the PDF instead of Type 3
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from make_gap_figures import load, name, save, RCOL

def band(d, pmin):
    m = d["P"] >= pmin
    return np.quantile(d["S"][m], 0.10), np.quantile(d["S"][m], 0.90)

def share_panel(D, keys, ax, pmin):
    """Share of primes inside the band per decade of p: one line per set, or (more than 8 sets) one line per r, pooled over the sets."""
    edges = 10.0 ** np.arange(1, 9); mids = np.sqrt(edges[:-1] * edges[1:])
    def shares(k):
        d = D[k]; lo, hi = band(d, pmin); inside = (d["S"] >= lo) & (d["S"] <= hi); out = []
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            m = (d["P"] >= a) & ((d["P"] < b) | (i == len(edges) - 2))
            out.append((inside[m].sum(), m.sum()))
        return np.array(out, float)
    groups = {k: [k] for k in keys} if len(keys) <= 8 else {r: [k for k in keys if D[k]["r"] == r] for r in sorted({D[k]["r"] for k in keys})}
    for g, ks in groups.items():
        tot = sum(shares(k) for k in ks); ok = tot[:, 1] >= 5; r = D[ks[0]]["r"]
        ax.plot(mids[ok], tot[ok, 0] / tot[ok, 1], "-o", ms=2.4, lw=0.9, color=RCOL[r], alpha=0.8, mew=0)
        if len(keys) > 8: ax.plot([], [], "-o", ms=2.4, lw=0.9, color=RCOL[r], label="$r=%d$" % r)
    if len(keys) > 8: ax.legend(frameon=False, fontsize=6.5, loc="lower right", handlelength=1.2, labelspacing=0.2, borderaxespad=0.2)
    ax.axhline(0.8, color="#222", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlim(10, 1e8)
    ax.set_xticks([1e2, 1e4, 1e6, 1e8]); ax.set_title("share in the band", fontsize=8); ax.tick_params(labelsize=7.5); ax.set_xlabel("$p$ (log scale)", labelpad=1, fontsize=7.5)
    ax.grid(True, color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)

FIT = "#c4123f"                          # colour of the least-squares line

def frac(r):
    f = Fraction(2, 3 * r); return r"$\alpha=-%d/%d\approx$ $-%.2f$" % (f.numerator, f.denominator, float(f))

def fit_line(d, pmin):
    """Least-squares line of ln(eta - g_L) against ln p over p >= pmin, both slope and constant free."""
    m = d["P"] >= pmin
    slope, icpt = np.polyfit(np.log(d["P"][m]), np.log(d["Y"][m]), 1)
    x = np.logspace(math.log10(pmin), math.log10(d["P"].max()), 100)
    return slope, x, np.exp(icpt) * x ** slope

def top_legend(fig, pmin, y):
    """One legend for the whole figure, centred at height y."""
    h = [Line2D([], [], color="#222", lw=1.0), Line2D([], [], color=FIT, lw=1.2, ls=(0, (4, 2)))]
    fig.legend(h, [r"predicted $\alpha=-2/(3r)$,  $r$ = number of primes in $L$", r"fitted $\alpha$ ($p \geq 10^{%d}$)" % round(math.log10(pmin))],
               loc="center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False, fontsize=8, handlelength=2.4)

def panel(ax, d, pmin, xmin, title, logy, note=False):
    m = d["P"] >= xmin; P, Y = d["P"][m], d["Y"][m]; lo, hi = band(d, pmin)
    x = np.logspace(math.log10(xmin), math.log10(d["P"].max()), 200); c = x ** d["a0"]
    ax.fill_between(x, lo * c, hi * c, color=RCOL[d["r"]], alpha=0.16, lw=0)
    ax.plot(x, d["C"] * c, color="#222", lw=1.0)
    ax.plot(P, Y, "o", ms=1.9, mew=0, color=RCOL[d["r"]], alpha=0.75)
    slope, fx, fy = fit_line(d, pmin)
    ax.plot(fx, fy, color=FIT, lw=1.2, ls=(0, (4, 2)))
    if note:                              # short figure: predicted (black) and fitted (red) slope between title and panel
        ax.text(0.5, 1.13, frac(d["r"]), transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="#222")
        ax.text(0.5, 1.02, r"$\alpha=%.2f$" % slope, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color=FIT)
    else: ax.text(0.96, 0.96, r"$\alpha=%.2f$" % slope, transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=FIT)
    ax.set_xscale("log"); ax.set_xlim(xmin, 1.6 * d["P"].max()); ax.set_xticks([1e2, 1e4, 1e6])
    if logy:
        ax.set_yscale("log"); ax.set_ylim(0.3 * lo * d["P"].max() ** d["a0"], 4 * hi * xmin ** d["a0"])
    else: ax.set_ylim(0, 1.25 * hi * xmin ** d["a0"])
    ax.set_title(title, fontsize=8, pad=26 if note else 6); ax.tick_params(labelsize=7.5); ax.grid(True, color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)

def figure_by_r(D, keys, ncol, out, nm, pmin, xmin, h, logy, share=False, titles=None):
    """One block of rows for each r (sets of the same size side by side, ncol per row); the band-share panel ends the last row."""
    rs = sorted({D[k]["r"] for k in keys}); rows = []
    for r in rs:
        ks = [k for k in keys if D[k]["r"] == r]
        rows += [ks[i:i + ncol] for i in range(0, len(ks), ncol)]
    if share and len(rows[-1]) == ncol: rows.append([])
    fig, axs = plt.subplots(len(rows), ncol, figsize=(7.2, h * len(rows)), squeeze=False)
    for i, row in enumerate(rows):
        for j in range(ncol):
            ax = axs[i, j]
            if j < len(row): panel(ax, D[row[j]], pmin, xmin, (titles or {}).get(row[j], "$%s$" % name(row[j])), logy)
            elif share and j == ncol - 1 and i == len(rows) - 1: share_panel(D, keys, ax, pmin)
            else: ax.axis("off")
        if row: axs[i, 0].set_ylabel(r"$\eta(G_p(L)) - g_L$" + ("\n(log scale)" if logy else ""), fontsize=7.5)
    for j in range(ncol):
        for i in range(len(rows) - 1, -1, -1):
            if axs[i, j].axison: axs[i, j].set_xlabel("$p$ (log scale)", labelpad=1, fontsize=7.5); break
    H = h * len(rows)
    fig.tight_layout(w_pad=0.3, h_pad=0.6, rect=[0.05, 0, 1, 1 - 0.25 / H])
    top_legend(fig, pmin, 1 - 0.12 / H)
    for i, row in enumerate(rows):                       # one rotated label for each block of rows with the same r, in the left margin
        if row and (i == 0 or not rows[i - 1] or D[rows[i - 1][0]]["r"] != D[row[0]]["r"]):
            last = max(j for j, rw in enumerate(rows) if rw and D[rw[0]]["r"] == D[row[0]]["r"])
            y = 0.5 * (axs[i, 0].get_position().y1 + axs[last, 0].get_position().y0)
            fig.text(0.022, y, "$r=%d$\n" % D[row[0]]["r"] + frac(D[row[0]]["r"]), rotation=90, ha="center", va="center", fontsize=8.5, color="#222")
    save(fig, out, nm)

# The two figures of the paper are drawn at their printed size (7.0 in, the text width), so a font size here is the size on the page.
WIDTH, FS = 7.0, 9

def legend_lines():
    return [Line2D([], [], color="#222", lw=1.0), Line2D([], [], color=FIT, lw=1.2, ls=(0, (4, 2)))]

def p10(pmin): return r"$p \geq 10^{%d}$" % round(math.log10(pmin))

def figure_row(D, keys, out, nm, pmin, xmin, h, logy):
    """Figure 1: one row of panels, one per set; predicted (black) and fitted (red) slope above each panel."""
    fig, axs = plt.subplots(1, len(keys), figsize=(WIDTH, h))
    for ax, k in zip(axs, keys):
        panel(ax, D[k], pmin, xmin, "", logy, note=True)
        for t, y in zip(ax.texts, (1.14, 1.01)): t.set_fontsize(FS); t.set_y(y)
        ax.set_title("$%s$" % name(k), fontsize=FS, pad=28); ax.minorticks_off(); ax.tick_params(labelsize=FS, pad=2, length=2.5)
        ax.set_xticks([1e2, 1e4, 1e6])
    axs[0].set_ylabel(r"$\eta(G_p(L)) - g_L$" + ("\n(log scale)" if logy else ""), fontsize=FS, labelpad=1)
    fig.subplots_adjust(left=0.115, right=0.99, top=1 - 0.83 / h, bottom=0.47 / h, wspace=0.42)
    fig.text(0.115 + 0.875 / 2, 0.06 / h, "$p$ (log scale)", ha="center", va="bottom", fontsize=FS)
    fig.legend(legend_lines(), [r"predicted $\alpha=-2/(3r)$,  $r$ = number of primes in $L$", r"fitted $\alpha$ (" + p10(pmin) + ")"],
               loc="center", bbox_to_anchor=(0.55, 1 - 0.10 / h), ncol=2, frameon=False, fontsize=FS, handlelength=2.4)
    save(fig, out, nm)

def figure_grid(D, keys, out, nm, pmin, xmin, H, logy, ncol=5):
    """Figure A.1: a block of rows for each r. Every panel has numbers on both axes and both slopes, predicted (black) and fitted (red);
    the panels with the same r share one vertical range, which contains every point. Legend and predicted slopes in the last row."""
    rows = []
    for r in sorted({D[k]["r"] for k in keys}):
        ks = [k for k in keys if D[k]["r"] == r]; rows += [ks[i:i + ncol] for i in range(0, len(ks), ncol)]
    rng = {}
    for r in {D[k]["r"] for k in keys}:
        ds = [D[k] for k in keys if D[k]["r"] == r]
        lo = min(0.3 * band(d, pmin)[0] * d["P"].max() ** d["a0"] for d in ds); hi = max(4 * band(d, pmin)[1] * xmin ** d["a0"] for d in ds)
        rng[r] = (lo / 1.6, hi * (hi / lo) ** 0.20) if logy else (0, hi / 2.5)      # room for the two slopes at the top right
    left, right, top, bottom = 0.40, 0.03, 0.17, 0.36                               # margins, in inches
    cw, ch = (WIDTH - left - right) / ncol, (H - top - bottom) / len(rows); yl, xl, gap = 0.34, 0.165, 0.17
    fig = plt.figure(figsize=(WIDTH, H))
    for i, row in enumerate(rows):
        for j, k in enumerate(row):
            d = D[k]; r = d["r"]
            ax = fig.add_axes([(left + j * cw + yl) / WIDTH, (H - top - (i + 1) * ch + xl + 0.03) / H, (cw - yl - 0.03) / WIDTH, (ch - xl - gap - 0.03) / H])
            panel(ax, d, pmin, xmin, "", logy); fit = ax.texts[0]
            fit.set_fontsize(FS); fit.set_position((1.0, 0.775))
            ax.text(1.0, 0.985, r"$\alpha=-%.2f$" % (2 / (3 * r)), transform=ax.transAxes, ha="right", va="top", fontsize=FS, color="#111")
            lo, hi = rng[r]; ax.set_ylim(lo, hi); ax.minorticks_off(); ax.set_title("$%s$" % name(k), fontsize=FS, pad=2)
            if logy:
                e0, e1 = math.ceil(math.log10(lo)), math.floor(math.log10(hi))
                ax.set_yticks([10.0 ** e for e in (range(-5, e1 + 1, 2) if r == 1 else range(e0, e1 + 1, 2 if r == 2 else 1))])
            ax.tick_params(labelsize=FS, pad=1.5, length=2.5)
    for r in rng:
        ii = [i for i, w in enumerate(rows) if D[w[0]]["r"] == r]
        fig.text(0.27 / WIDTH, (H - top - (ii[0] + ii[-1] + 1) / 2 * ch) / H, "$r=%d$" % r, rotation=90, ha="center", va="center", fontsize=FS)
    fig.text(0.08 / WIDTH, 0.5 + (bottom - top) / 2 / H, r"$\eta(G_p(L)) - g_L$" + (" (log scale)" if logy else ""), rotation=90, ha="center", va="center", fontsize=FS)
    fig.text((left + yl + (cw - yl) / 2) / WIDTH, 0.05 / H, "$p$ (log scale)", ha="center", va="bottom", fontsize=FS)
    x, y = left + cw + yl, H - top - (len(rows) - 1) * ch                            # free part of the last row
    fig.legend(legend_lines(), [r"predicted: $\alpha=-2/(3r)$, where $r$ is the number of primes in $L$", r"fitted: $\alpha$ from least squares over " + p10(pmin)],
               loc="upper left", bbox_to_anchor=((x - 0.1) / WIDTH, (y - 0.05) / H), frameon=False, fontsize=FS, handlelength=2.4, labelspacing=0.35, borderaxespad=0)
    for r in rng:
        f = Fraction(2, 3 * r)
        fig.text((x + 1.65 * ((r - 1) % 3)) / WIDTH, (y - 0.62 - 0.19 * ((r - 1) // 3)) / H, r"$r=%d$:  $-%d/%d\approx-%.2f$" % (r, f.numerator, f.denominator, float(f)),
                 ha="left", va="center", fontsize=FS)
    save(fig, out, nm)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", default=os.path.join(here, "..", "data")); ap.add_argument("--out", default=here)
    ap.add_argument("--extra", action="store_true", help="also draw fig_gap_curves for L_1..L_7 (not in the paper)")
    ap.add_argument("--linear", action="store_true", help="linear vertical axes (default: logarithmic, labelled as such)")
    ap.add_argument("--share", action="store_true", help="also draw fig_gap_curves_all_share, the 31 sets with a panel for the share of primes in the band (not in the paper)")
    ap.add_argument("--pmax", type=float, default=3.1e7, help="drop primes above this; 3.1e7 is the range every set has (sets containing 11 stop at 30000001)")
    ap.add_argument("--all-primes", action="store_true", help="use every prime of each set; by default only the primes common to all sets are used, so every panel has the same primes")
    ap.add_argument("--pmin", type=float, default=1e4); ap.add_argument("--xmin", type=float, default=1e2)
    a = ap.parse_args(); D = load(a.data, a.pmin, a.pmax, common=not a.all_primes); logy = not a.linear; sfx = "_linear" if a.linear else ""
    k7 = ["2", "3", "5", "2-3", "2-5", "3-5", "2-3-5"]
    if a.extra: figure_by_r(D, k7, 3, a.out, "fig_gap_curves" + sfx, a.pmin, a.xmin, 1.5, logy, a.share, {k: r"$L_%d=%s$" % (i + 1, name(k)) for i, k in enumerate(k7)})
    kc = ["2", "2-3", "2-3-5", "2-3-5-7", "2-3-5-7-11"]
    figure_row(D, kc, a.out, "fig_gap_curves_chain" + sfx, a.pmin, a.xmin, 2.3, logy)
    ka = sorted(D, key=lambda k: (D[k]["r"], [int(v) for v in k.split("-")]))
    figure_grid(D, ka, a.out, "fig_gap_curves_all" + sfx, a.pmin, a.xmin, 7.75, logy)
    if a.share: figure_by_r(D, ka, 5, a.out, "fig_gap_curves_all_share" + sfx, a.pmin, a.xmin, 1.2, logy, True)
    print("wrote fig_gap_curves_chain, fig_gap_curves_all (.pdf, .png)")
