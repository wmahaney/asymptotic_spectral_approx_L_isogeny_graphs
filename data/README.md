# Data

| File | What | Written by |
| --- | --- | --- |
| `spectra/eig.bin`, `spectra/meta.json` | Joint normalized eigentuples `x_l = a_l / sqrt(l)` of the Hecke operators `T_l`, `l in {2,3,5,7,11,13,17,19,23,29,31}`, on `S(p,2)`, trivial eigentuple removed. 462 primes: every prime `11 <= p <= 3000` with `s(p,2) >= 1`, 30 log-spaced primes up to 100003, and 126001, 159013, 200003, 252001, 317003, 400009, 531457. | `harvest/compute_spectra.py` |
| `edge/2-3-5-7/edge.json` | Largest and smallest non-trivial eigenvalue of `G_p(L)` for the 15 non-empty `L` in `{2,3,5,7}`; 65 primes from 100003 to 100000007. | `harvest/compute_edge.py`, `harvest/harvest_gap.py` |
| `edge/2-3-5-7-11/edge.json` | The same for the 31 non-empty `L` in `{2,3,5,7,11}`; 22 primes from 100003 to 30000001. | the same |
| `gap_data_all.csv` | One row for each `(L, p)`, 15872 rows, 31 sets. | `figures/make_gap_data.py` |
| `gap_exponents_all.csv` | For each `L`: fitted exponent, its standard error, `-2/(3r)`, the constant `C_L` (`gamma_L` in the paper), number of primes used, largest prime used (with the default `--pmin 1e4 --pmax 3.1e7`). | `figures/make_gap_figures.py` |
| `ramanujan_p15000.json` | Largest non-trivial `|lambda|` of `G_p(L)` for `L = {2,3}, {2,5}, {3,5}, {2,3,5}` (keys `L4` to `L7`; these sets are called `L_1` to `L_4` in Example 9.1 and Table 1 of the paper) and all 1749 primes `11 <= p <= 14983` with `s(p,2) >= 1`. | `ramanujan/check_ramanujan.py` |

## Formats

**`eig.bin`**: little-endian float32, row-major, 11 numbers per row (one for each `l` in `meta.json["ells"]`), 287991 rows, primes in increasing order. The rows of `meta["primes"][i]` are `offsets[i]` to `offsets[i] + dims[i]`. Entries with `l = p` are NaN. An eigenvalue of `G_p(L)` is `sum_{l in L} sqrt(l) x_l`.

    import json, numpy as np
    m = json.load(open("spectra/meta.json"))
    X = np.fromfile("spectra/eig.bin", "<f4").reshape(-1, len(m["ells"]))

**`edge.json`**: `{"ells": [...], "primes": [...], "max": [[...]], "min": [[...]], "matvecs": [...]}`. Row `i` belongs to `primes[i]`; column `m - 1` belongs to the subset with bit mask `m`, where bit `k` is set when `ells[k]` is in `L`. `matvecs` is the largest number of Lanczos steps used at that prime.

**`gap_data_all.csv`**: columns `L` (for example `2-3-11`), `r`, `p`, `lambda_max`, `lambda_min`, `eta_minus_gL = 2 b_L - max(|lambda_max|, |lambda_min|)`, `source`. Source `dense` means the row comes from `spectra/` (`p <= 531457`), `lanczos` from `edge/`. Each of the 15 sets inside `{2,3,5,7}` has 544 primes, and the sets containing 11 have 482; in the window `100 <= p <= 3 * 10^7` used by the figures these are 518 and 463.
