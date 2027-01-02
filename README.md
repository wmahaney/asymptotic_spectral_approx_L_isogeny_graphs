# Asymptotic Spectral Approximation for L-Isogeny Graphs: data and code

This repository accompanies the paper "Asymptotic Spectral Approximation for L-Isogeny Graphs" by William E. Mahaney. It contains data, harvesting code, and visualizations for some results in the paper related to spectral gap decay.

Numbers of theorems, examples, figures and tables refer to the version of the paper of January 2027; the LaTeX label is given as well, in case the numbering changes.

## What is computed

For a prime `p` and a finite set of primes `L` not containing `p`, `G_p(L)` is the supersingular `L`-isogeny graph: its vertices are the supersingular `j`-invariants in characteristic `p` and its adjacency matrix is `A_p(L) = sum_{l in L} A_p(l)`. Write `r = #L`, `b_L = sum_{l in L} sqrt(l)`, and let `eta(G_p(L))` be the spectral gap and `g_L` its limit, so that

    eta(G_p(L)) - g_L = 2 b_L - max |lambda|,

the maximum being over the non-trivial eigenvalues `lambda` of `G_p(L)`. The data are the largest and smallest non-trivial eigenvalue of `G_p(L)` for every non-empty `L` inside `{2,3,5,7,11}` (31 sets) and several hundred primes `p` up to `10^8`. The figures compare the excess `eta(G_p(L)) - g_L` with `C_L p^(-2/(3r))` (the constant `C_L` is written `gamma_L` in the paper, and `r` is `#L`).

## Layout

| Folder | Contents |
| --- | --- |
| `harvest/` | Code that builds the graphs and computes eigenvalues: `compute_spectra.py` (full spectra), `compute_edge.py` (extreme eigenvalues by Lanczos), `harvest_gap.py` (resumable driver for many primes). |
| `data/` | Harvested data and the tables derived from it. See [`data/README.md`](data/README.md). |
| `figures/` | Scripts that turn the data into the figures of the paper, and the figures themselves. |
| `ramanujan/` | Check of which `G_p(L)` are Ramanujan for `p <= 15000`. |
| `visualizer/` | Interactive page: the spectrum of `G_p(L)` against its limit law and against the paper's discrepancy bound, for any `L` inside `{2,...,31}`. |

## Figures and tables in the paper

| File | Item in the paper | Made by |
| --- | --- | --- |
| `figures/fig_gap_curves_chain.pdf` | Figure 1 (label `fig:gap`), in the example on spectral gap decay (Example 9.2): the nested sets `{2}`, `{2,3}`, `{2,3,5}`, `{2,3,5,7}`, `{2,3,5,7,11}` | `figures/make_gap_curves.py` |
| `figures/fig_gap_exponent_all.pdf` | Not in the paper: fitted exponent for all 31 sets against `-2/(3r)` | `figures/make_gap_figures.py` |
| `figures/fig_gap_curves_all.pdf` | Figure A.1 (label `fig:gapall`), Appendix A: all 31 sets | `figures/make_gap_curves.py` |
| output of `ramanujan/ramanujan_cutoffs.py` | Table 1 (label `tab:RamanujanCutoffs`, Example 9.1) | `ramanujan/` |

Axes. In `fig_gap_curves_chain` and `fig_gap_curves_all` both axes are logarithmic and are labelled "(log scale)"; nothing is rescaled, the points are `(p, eta(G_p(L)) - g_L)`. In `fig_gap_curves_all` the panels with the same `r` share one vertical range, which contains every point. In `fig_gap_exponent_all` both axes are linear. All three use the common range `p <= 3 * 10^7`, which every set has (the sets containing 11 stop at `p = 30000001`). The two curve figures also use only the primes that every set has, so each of their 31 panels shows the same 463 primes from 101 to 30000001: all 405 primes from 100 to 3000 and a sample of 58 above, with full spectra for the 442 primes up to 531457 and Lanczos for the 21 primes from 600011 up; 48 of them have `p >= 10^4`. `--all-primes` uses every prime of each set instead (518 for the sets without 11).

How the curve and the constant are chosen. In the two curve figures the exponent `-2/(3r)` is not fitted. The constant `C_L` is the median of `(eta(G_p(L)) - g_L) p^(2/(3r))` over the primes `p >= 10^4`, and the shaded band uses the 10% and 90% quantiles in place of the median. The dashed line in the two curve figures is the best fit, with its slope `alpha` printed in red in each panel, next to the predicted slope in black: there `C` and `alpha` are both free, fitted by least squares over `10^4 <= p <= 3 * 10^7`. In the exponent figure `C` and the exponent are fitted together by least squares to `ln(eta - g_L)` against `ln p` over `10^4 <= p <= 3 * 10^7`, and the bars are one standard error of the slope. The standard errors treat the primes as independent, which they need not be.

## Reproducing, end to end

Requirements: Python 3 with `numpy`, `scipy`, `matplotlib`, `cypari2` (which needs PARI/GP) and `threadpoolctl`.

    pip install -r requirements.txt

**Step 1: full spectra for `p <= 531457`** (writes `data/spectra/eig.bin` and `meta.json`; about 2 hours on 4 cores with 15 GB; cost grows like `p^3`).

    cd harvest
    python3 compute_spectra.py --out ../data/spectra --dense 3000 --max 100000 --nlarge 30 \
            --extra 126000,159000,200000,252000,317000,400000,531441 --jobs 4

**Step 2: extreme eigenvalues for larger `p`** (writes `data/edge/<set>/edge.json`; linear in `p`, about `1.2e-4 * p` seconds per prime on a 12-thread desktop, so about 3.3 hours for one prime at `10^8`). The driver is resumable: run the same command again and finished primes are skipped.

    python3 harvest_gap.py --hours 9                              # subsets of {2,3,5,7}, 1e5 .. 3e7
    python3 harvest_gap.py --ells 2,3,5,7,11 --hours 9            # subsets of {2,3,5,7,11}
    python3 harvest_gap.py --dry-run                              # show the schedule and time estimate only

The committed data came from several such runs with different `--lo`, `--hi`, `--n`, `--primes` (December 2026); `data/README.md` lists the primes.

**Step 3: gap table** (reads steps 1 and 2, writes `data/gap_data_all.csv`).

    cd ../figures
    python3 make_gap_data.py

**Step 4: figures** (read `data/gap_data_all.csv` only; a few seconds).

    python3 make_gap_figures.py        # fig_gap_exponent_all, data/gap_exponents_all.csv
    python3 make_gap_curves.py         # fig_gap_curves_chain, fig_gap_curves_all

Options: `--pmax 1e9` uses all primes instead of the common range, `--all-primes` (curve figures) uses every prime of each set instead of the primes common to all sets, `--linear` draws linear vertical axes (files `*_linear`), `--extra` and `--share` also draw figures that are not in the paper. Both paper figures are drawn at their printed size, 7.0 inches wide with 9 pt text, so they should be included without rescaling.

**Ramanujan cutoffs.**

    cd ../ramanujan
    python3 check_ramanujan.py 15000 ../data/ramanujan_p15000.json    # a few minutes
    python3 ramanujan_cutoffs.py                                      # prints Table 1

**Visualizer.** The page reads `data/spectra/` and `data/edge/2-3-5-7/edge.json`, so it has to be served over http from the top folder of the repository (opening the file directly does not work). KaTeX and the fonts load from a CDN.

    python3 -m http.server 8000        # in the top folder; then open http://localhost:8000/visualizer/

It shows, for a selectable `L` and `p`: the histogram or CDF of the non-trivial eigenvalues with the limit law (the pushforward of the joint Kesten-McKay law); the measured discrepancy against the bound of the paper's discrepancy theorem (Theorem 1.2, label `thm:AllPurposeDistribution`); the largest non-trivial eigenvalue against the Ramanujan bound and the spectral edge `2 b_L`; and the bound far beyond the computed range.

To redraw the figures only, steps 3 and 4 run from the committed data with `numpy` and `matplotlib`.

## Method and checks

`compute_spectra.py` builds each `G_p(l)` from the roots of the modular polynomial `Phi_l(j, Y)` over `F_{p^2}` in PARI, symmetrizes with the weights `1/#Aut(E)`, splits by the Frobenius `j -> j^p`, and diagonalizes. For every `p` it checks the number of vertices against the genus formula, the out-degrees, symmetry, the residual of the simultaneous diagonalization, and that there is exactly one trivial eigentuple. `compute_edge.py` uses the same graph construction and a plain Lanczos recurrence kept orthogonal to the trivial eigenvector. At `p = 531457` its extremes agree with the full spectrum to about `2e-7` (the full spectra are stored in single precision), and at `p = 100000007`, `L = {2,3}`, a second start vector agreed to `4e-13`.

## Citing

See `CITATION.cff`; please cite the paper as well.

## License

MIT, see `LICENSE`.
