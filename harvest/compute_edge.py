"""Extreme non-trivial eigenvalues of G_p(L) for large p, without the full spectrum.

For each prime p the supersingular l-isogeny graphs are built as in compute_spectra.py, for l in ELLS
only (default 2,3,5,7; change with --ells, e.g. --ells 2,3,5,7,11 for all 31 subsets). For every non-empty subset L of ELLS the largest and the smallest non-trivial eigenvalue of
A_p(L) = sum_{l in L} A_p(l) are computed by a plain Lanczos recurrence on the
symmetrized matrix, kept orthogonal to the trivial eigenvector. Time and memory are linear in p.

Output: <out>/edge.json = {"ells": [...], "primes": [...], "max": [[...]], "min": [[...]], "matvecs": ...};
row i belongs to primes[i], column m-1 to the subset with bit mask m (bit k set <=> ELLS[k] in L).

Usage: python3 compute_edge.py --out ../data/edge/2-3-5-7 --primes 1000003,2000003,... [--ells 2,3,5,7] [--jobs 4] [--ckpt dir] [--lowmem]
An edge.json holds one prime set only: use a different --out for a different --ells.
"""
import argparse, json, os, time
import numpy as np
import compute_spectra as cs

ELLS = [2, 3, 5, 7]
G = {}

def graph(p, pool, ck):
    """cs.graph for ELLS, with the vertex list and the neighbour chunks saved under the prefix ck as they
    finish, so that a run that is cut off resumes where it stopped."""
    vf = ck + "_verts.npz"
    if os.path.exists(vf):
        z = np.load(vf); a, codes = int(z["a"]), z["codes"]
    else:
        a, b, C = cs.pari()("ssverts(%d)" % p)
        a, b, codes = int(a), int(b), cs.vs(C)
        np.savez(vf + ".tmp.npz", a=a, b=b, codes=codes); os.replace(vf + ".tmp.npz", vf)
    b = int(np.load(vf)["b"])
    parts = np.array_split(codes, max(1, len(codes) // 20000)); flat = []
    for g in range(0, len(parts), 32):
        f = "%s_nb_%d.npy" % (ck, g)
        if not os.path.exists(f):
            np.save(f + ".tmp.npy", np.concatenate(pool.map(cs.nbr_chunk, [(p, a, b, ELLS, c) for c in parts[g:g + 32]])))
            os.replace(f + ".tmp.npy", f)
            print("  p=%d neighbours %d/%d chunks" % (p, min(g + 32, len(parts)), len(parts)), flush=True)
        flat.append(f)
    # neighbour codes -> vertex indices one chunk file at a time, straight to int32, so the peak memory is
    # the int32 table (84 bytes per vertex) instead of two int64 copies of it
    order = np.argsort(codes); sc = codes[order]
    idx = np.empty(len(codes) * sum(l + 1 for l in ELLS), dtype=np.int32); o = 0
    for f in flat:
        c = np.load(f); pos = np.searchsorted(sc, c)
        assert np.all(sc[pos] == c), p                      # every neighbour is a known vertex
        idx[o:o + len(c)] = order[pos]; o += len(c); del c, pos
    assert o == len(idx), p
    del sc, order
    idx = idx.reshape(len(codes), sum(l + 1 for l in ELLS))
    nb, o = {}, 0
    for l in ELLS: nb[l] = idx[:, o:o + l + 1]; o += l + 1
    return codes, a, nb

def solve(mask, seed=0):
    """Plain Lanczos recurrence (no stored basis): both extreme Ritz values come from one Krylov sequence.
    Stops when neither extreme has moved by more than TOL over the last CHECK steps, twice in a row."""
    from scipy.sparse import csr_matrix
    from scipy.linalg import eigvalsh_tridiagonal
    n, d, v0 = G["n"], G["d"], G["v0"]
    L = [l for k, l in enumerate(ELLS) if mask >> k & 1]
    if G.get("lowmem"):
        nbs = [G["nb"][l] for l in L]; CH = 1 << 20
        class _A:                                     # A x computed from the neighbour table, in row chunks:
            def __matmul__(self, x):                  # no sparse matrix, so memory is the table plus a few vectors
                y = np.zeros(n)
                for s in range(0, n, CH):
                    for t in nbs: y[s:s + CH] += x[t[s:s + CH]].sum(axis=1)
                return y
        A = _A()
    else:
        idx = np.hstack([G["nb"][l] for l in L]); deg = idx.shape[1]
        A = csr_matrix((np.ones(idx.size, dtype=np.float32), idx.ravel(), np.arange(0, idx.size + 1, deg)), shape=(n, n))
        del idx
    rng = np.random.default_rng(mask + 16 * seed)
    v = rng.normal(size=n); v -= v0 * (v0 @ v); v /= np.linalg.norm(v)
    vp = np.zeros(n); beta = 0.0; al, be = [], []
    prev = None; calm = 0; CHECK, TOL = 40, 1e-9
    for k in range(1, 200001):
        w = d * (A @ (v / d))                       # D^{1/2} A D^{-1/2} v
        a = float(w @ v); w -= a * v; w -= beta * vp
        w -= v0 * (v0 @ w)                          # keep out of the trivial eigenvector
        beta = float(np.linalg.norm(w)); al.append(a); be.append(beta)
        vp = v; v = w / beta
        if k % CHECK == 0:
            ev = eigvalsh_tridiagonal(np.array(al), np.array(be[:-1]), select="i", select_range=(0, 0))[0], \
                 eigvalsh_tridiagonal(np.array(al), np.array(be[:-1]), select="i", select_range=(k - 1, k - 1))[0]
            if prev is not None and abs(ev[0] - prev[0]) < TOL and abs(ev[1] - prev[1]) < TOL:
                calm += 1
                if calm == 2: break
            else: calm = 0
            prev = ev
    return mask, float(ev[1]), float(ev[0]), k

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data"); ap.add_argument("--primes", required=True); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--lanczos-jobs", type=int, help="processes for the Lanczos stage (default: --jobs); each holds its own sparse matrix")
    ap.add_argument("--ckpt", help="directory for graph checkpoints (default: --out); delete g_<p>_* when done")
    ap.add_argument("--ells", default="2,3,5,7", help="the primes l; every non-empty subset is solved (2^k - 1 subsets)")
    ap.add_argument("--lowmem", action="store_true", help="no sparse matrix per subset: multiply straight from the neighbour table (for p > 1e8 on a small machine)")
    a = ap.parse_args()
    ELLS[:] = sorted(int(v) for v in a.ells.split(","))      # in place: solve() and graph() read the module list
    assert all(l in cs.ELLS for l in ELLS), "l must be one of %s" % cs.ELLS
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "edge.json")
    res = json.load(open(path)) if os.path.exists(path) else {"ells": ELLS, "primes": [], "max": [], "min": [], "matvecs": []}
    assert res["ells"] == ELLS, "%s holds l in %s; use another --out for --ells %s" % (path, res["ells"], a.ells)
    from multiprocessing import Pool, get_context
    for x in [int(v) for v in a.primes.split(",")]:
        p = int(cs.pari().nextprime(x))
        if p in res["primes"] or p in ELLS: continue
        t = time.time()
        with Pool(a.jobs) as pool:
            codes, _, nb = graph(p, pool, os.path.join(a.ckpt or a.out, "g_%d" % p))
        n = len(codes); assert n == cs.genus_dim(p) + 1
        aut = np.where(codes == 0, 6.0, np.where(codes == 1728 % p, 4.0, 2.0))
        d = np.sqrt(1.0 / aut)
        G.update(n=n, d=d, v0=d / np.linalg.norm(d), nb=nb, lowmem=a.lowmem)
        tg = time.time() - t
        with get_context("fork").Pool(min(a.lanczos_jobs or a.jobs, 2 ** len(ELLS) - 1)) as pool:      # forked, so the workers share the graph
            lf = os.path.join(a.ckpt or a.out, "g_%d_lanczos.json" % p)     # finished subsets, so a cut-off run resumes
            out = [tuple(o) for o in json.load(open(lf))] if os.path.exists(lf) else []
            done = {o[0] for o in out}
            for o in pool.imap_unordered(solve, [m for m in range(2 ** len(ELLS) - 1, 0, -1) if m not in done]):
                out.append(o); json.dump(out, open(lf + ".tmp", "w")); os.replace(lf + ".tmp", lf)
            out.sort()
        i = sum(q < p for q in res["primes"])
        res["primes"].insert(i, p); res["max"].insert(i, [o[1] for o in out]); res["min"].insert(i, [o[2] for o in out]); res["matvecs"].insert(i, max(o[3] for o in out))
        json.dump(res, open(path, "w"))
        print("p=%d n=%d graph %.0fs lanczos %.0fs max matvecs %d  L={2,3}: %.7f %.7f" % (p, n, tg, time.time() - t - tg, res["matvecs"][i], out[2][1], out[2][2]), flush=True)
