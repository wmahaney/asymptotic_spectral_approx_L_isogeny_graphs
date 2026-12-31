"""Joint Hecke eigentuples of T_l on S(p,2) for l in ELLS, from supersingular isogeny graphs.

For each prime p the script builds the adjacency matrices A_p(l) of the supersingular l-isogeny
graphs G_p(l) (vertices: supersingular j-invariants in F_{p^2}; the edges out of j are the roots of
the modular polynomial Phi_l(j, Y), with multiplicity), conjugates them to symmetric matrices with
the weights 1/#Aut(E) (relation (eq:reversible) of the paper), and diagonalizes them simultaneously.
The trivial eigentuple (l+1)_l is removed. What is left is the multiset Lambda_p of the paper, stored
normalized: x_l = a_l / sqrt(l) in [-2, 2].

To reach large p the matrices are first split by the Frobenius j -> j^p, which permutes the vertices
and commutes with every A_p(l) (it is minus the Atkin-Lehner involution W_p on S(p,2)). The symmetric
and antisymmetric parts have about half the dimension each and are diagonalized separately.

Checks made for every p: number of vertices = 1 + s(p,2) by the genus formula; out-degree l+1;
symmetry after conjugation; residual of the simultaneous diagonalization; |x_l| <= 2; exactly one
trivial eigentuple.

Output (in the folder given by --out): eig.bin (float32, little endian, row-major, one row of
len(ELLS) numbers per eigentuple, primes in increasing order) and meta.json (primes, dimensions,
row offsets). Entries with l = p are NaN. Finished primes are kept in <out>/cache, and for large p
also the graph and each finished block, so a run can be resumed or extended.

Usage: python3 compute_spectra.py --out data [--dense 3000] [--max 100000] [--nlarge 30]
                                  [--extra 126001,159017,...] [--jobs 4]
Needs numpy, scipy, cypari2, threadpoolctl.
"""
import argparse, json, math, os, time
import numpy as np

ELLS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
BIG = 110000          # above this p: one prime at a time, graph built in parallel, threaded eigen-solver

GP = r"""
startj(p) = {
  if(p % 4 == 3, return(1728));
  if(p % 3 == 2, return(0));
  my(cm = [[-7,-3375],[-8,8000],[-11,-32768],[-19,-884736],[-43,-884736000],[-67,-147197952000],[-163,-262537412640768000]]);
  for(i = 1, #cm, if(kronecker(cm[i][1], p) == -1, return(cm[i][2])));
  forstep(D = -15, -100000, -1,
    if(isfundamental(D) && kronecker(D, p) == -1,
      my(g = ffgen([p,2], 't), R = polrootsmod(polclass(D), g)); return(R[1])));
}
sscode(j, p) = {
  my(q = j.pol); lift(polcoef(q, 0)) + p * lift(polcoef(q, 1));
}
ssverts(p) = {
  my(g = ffgen([p,2], 't), V = List(), C = List(), M = Map(), Phi = polmodular(2) * Mod(1, p), k = 1, F, j, c, T = lift(g.mod));
  j = startj(p) * g^0; c = sscode(j, p);
  listput(V, j); listput(C, c); mapput(M, c, 1);
  while(k <= #V,
    F = factor(subst(Phi, 'x, V[k]));
    for(n = 1, #F~,
      j = -polcoef(F[n,1], 0); c = sscode(j, p);
      if(!mapisdefined(M, c), listput(V, j); listput(C, c); mapput(M, c, 1)));
    k++);
  [polcoef(T, 1), polcoef(T, 0), Str(Vecsmall(C))];
}
ssnbrs(p, a, b, Ls, codes) = {
  my(g = ffgen(Mod(1, p) * ('t^2 + a*'t + b), 't), Phi, out = List(), j, F);
  Phi = vector(#Ls, i, polmodular(Ls[i]) * Mod(1, p));
  for(k = 1, #codes,
    j = (codes[k] % p) + (codes[k] \ p) * g;
    for(i = 1, #Ls,
      F = factor(subst(Phi[i], 'x, j));
      for(n = 1, #F~,
        if(poldegree(F[n,1]) != 1, error("non-linear factor"));
        for(e = 1, F[n,2], listput(out, sscode(-polcoef(F[n,1], 0), p))))));
  Str(Vecsmall(out));
}
"""

def genus_dim(p):
    """s(p,2) = genus of X_0(p)."""
    return (p - 13) // 12 if p % 12 == 1 else (p + 1) // 12

def primes_upto(n):
    s = bytearray([1]) * (n + 1); s[0:2] = b"\0\0"
    for i in range(2, int(n ** .5) + 1):
        if s[i]: s[i * i::i] = bytearray(len(s[i * i::i]))
    return [i for i in range(n + 1) if s[i]]

_pari = None
def pari():
    global _pari
    if _pari is None:
        import cypari2
        _pari = cypari2.Pari(); _pari.allocatemem(int(float(os.environ.get("GP_STACK_GB", "3")) * 10 ** 9), silent=True)
        for fn in GP.strip().split("\n}\n"):          # one definition per call, on one line
            body = " ".join(x.strip() for x in fn.replace("= {", "=", 1).rstrip("}\n ").splitlines())
            _pari(body)
    return _pari

def vs(gen):
    """PARI string 'Vecsmall([..])' -> int64 array."""
    s = str(gen)
    return np.array(s[s.index("[") + 1:s.rindex("]")].split(","), dtype=np.int64) if "[]" not in s else np.zeros(0, np.int64)

def nbr_chunk(args):
    p, a, b, ls, codes = args
    return vs(pari()("ssnbrs(%d, %d, %d, %s, Vecsmall(%s))" % (p, a, b, ls, list(map(int, codes)))))

def graph(p, pool=None, ells=None):
    """Vertex codes c0 + p*c1 (j = c0 + c1 t), the trace term a of the modulus t^2 + a t + b, and for each l != p
    an (n, l+1) array of neighbour indices."""
    a, b, C = pari()("ssverts(%d)" % p)
    a, b, codes = int(a), int(b), vs(C)
    ls = [l for l in (ells or ELLS) if l != p]
    if pool is None:
        flat = nbr_chunk((p, a, b, ls, codes))
    else:
        parts = np.array_split(codes, max(1, min(len(codes) // 50, 32), len(codes) // 20000))
        flat = np.concatenate(pool.map(nbr_chunk, [(p, a, b, ls, c) for c in parts]))
    order = np.argsort(codes); pos = np.searchsorted(codes[order], flat)
    assert np.all(codes[order][pos] == flat), p            # every neighbour is a known vertex
    idx = order[pos].astype(np.int32).reshape(len(codes), sum(l + 1 for l in ls))
    nb, o = {}, 0
    for l in ls: nb[l] = idx[:, o:o + l + 1]; o += l + 1
    return codes, a, nb

def eigentuples(p, pool=None, seed=0, log=None, pre=None, ckpt=None):
    """pre: a graph already built by graph(); ckpt: path prefix where each finished block is saved."""
    import gc
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.linalg import eigh
    t0 = time.time()
    codes, a, nb = pre if pre is not None else graph(p, pool)
    n = len(codes); s = genus_dim(p)
    assert n == s + 1, (p, n, s)
    if log: log("  graph %d vertices %.0fs" % (n, time.time() - t0))
    aut = np.where(codes == 0, 6.0, np.where(codes == 1728 % p, 4.0, 2.0))
    d = np.sqrt(1.0 / aut)                       # W^{1/2}, W = diag(1/#Aut)
    rows = np.arange(n)
    S = {}
    for l, idx in nb.items():
        A = coo_matrix((np.ones(idx.size), (np.repeat(rows, l + 1), idx.ravel())), shape=(n, n)).tocsr()
        Sl = A.multiply(d[:, None]).multiply(1.0 / d[None, :]).tocsr()
        assert abs(Sl - Sl.T).max() < 1e-12, (p, l)
        S[l] = Sl
    # Frobenius: j = c0 + c1 t  ->  c0 + c1 (-a - t)
    c0, c1 = codes % p, codes // p
    conj = ((c0 - a * c1) % p) + p * ((-c1) % p)
    order = np.argsort(codes); fr = order[np.searchsorted(codes[order], conj)]
    assert np.all(codes[fr] == conj) and np.all(fr[fr] == rows), p
    fix, lo = rows[fr == rows], rows[fr > rows]
    r2 = math.sqrt(0.5)
    def basis(sign):
        k0 = len(fix) if sign > 0 else 0
        r = np.concatenate([fix if sign > 0 else fix[:0], lo, fr[lo]])
        c = np.concatenate([np.arange(k0), k0 + np.arange(len(lo)), k0 + np.arange(len(lo))])
        v = np.concatenate([np.ones(k0), np.full(len(lo), r2), np.full(len(lo), sign * r2)])
        return csr_matrix((v, (r, c)), shape=(n, k0 + len(lo)))
    rng = np.random.default_rng(seed + p)
    coef = {l: rng.normal() for l in S}
    out, resid = [], 0.0
    for sign in (1, -1):
        B = basis(sign); nbk = B.shape[1]
        if nbk == 0: continue
        if ckpt and os.path.exists("%s_%d.npz" % (ckpt, sign)):
            z = np.load("%s_%d.npz" % (ckpt, sign)); out.append(z["X"]); resid = max(resid, float(z["resid"])); continue
        Sb = {l: (B.T @ Sl @ B).tocsr() for l, Sl in S.items()}
        C = np.zeros((nbk, nbk), order="F")          # Fortran order, so that LAPACK works in place
        for l, M in Sb.items(): C += coef[l] * M.toarray() if nbk < 3000 else 0
        if nbk >= 3000:
            Cs = sum(coef[l] * M for l, M in Sb.items()).tocoo(); C[Cs.row, Cs.col] = Cs.data; del Cs
        t1 = time.time()
        _, U = eigh(C, overwrite_a=True, driver="evd" if nbk < 15000 else "evr", check_finite=False)
        del C
        X = np.full((nbk, len(ELLS)), np.nan)
        for l, M in Sb.items():
            lam = np.empty(nbk)
            for q in range(0, nbk, 2048):          # in column blocks, to bound the memory
                Uq = U[:, q:q + 2048]; SU = M @ Uq
                lq = np.einsum("ij,ij->j", Uq, SU); lam[q:q + 2048] = lq
                resid = max(resid, float(np.abs(SU - Uq * lq).max()))
            X[:, ELLS.index(l)] = lam / math.sqrt(l)
        del U, Sb; gc.collect()
        if ckpt:
            np.savez("%s_%d.tmp.npz" % (ckpt, sign), X=X, resid=resid); os.replace("%s_%d.tmp.npz" % (ckpt, sign), "%s_%d.npz" % (ckpt, sign))
        if log: log("  block %+d dim %d eig %.0fs" % (sign, nbk, time.time() - t1))
        out.append(X)
    X = np.vstack(out)
    triv = np.array([(l + 1) / math.sqrt(l) for l in ELLS])
    dist = np.nanmax(np.abs(X - triv), axis=1)
    k = int(np.argmin(dist))
    assert dist[k] < 1e-7 and np.sum(dist < 1e-3) == 1, (p, dist[k])
    X = np.delete(X, k, axis=0)
    assert resid < 1e-6, (p, resid)
    assert np.nanmax(np.abs(X)) <= 2 + 1e-9, (p, np.nanmax(np.abs(X)))
    return X[np.lexsort(X.T[::-1])], resid

def cache_path(out, p): return os.path.join(out, "cache", "%d.npy" % p)

def work_small(args):
    p, out = args
    from threadpoolctl import threadpool_limits
    t = time.time()
    with threadpool_limits(1):
        X, resid = eigentuples(p)
    np.save(cache_path(out, p), X.astype("<f4"))
    return p, len(X), resid, time.time() - t

def write_bundle(out, done, dense):
    """Pack the cached primes in `done` into <out>/eig.bin and <out>/meta.json."""
    off = 0; meta = {"ells": ELLS, "primes": [], "dims": [], "offsets": [], "dense_upto": dense}
    with open(os.path.join(out, "eig.bin"), "wb") as f:
        for p in done:
            X = np.load(cache_path(out, p)); assert X.shape[1] == len(ELLS)
            f.write(X.astype("<f4").tobytes())
            meta["primes"].append(p); meta["dims"].append(len(X)); meta["offsets"].append(off); off += len(X)
    meta["rows"] = off
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    print("wrote", len(done), "primes,", off, "eigentuples", flush=True)

def run_big(p, out, jobs, log=lambda m: print(m, flush=True)):
    """One large prime: graph built by a pool of `jobs` PARI workers, then the threaded dense eigen-solver.
    The graph and each finished block are kept in <out>/cache/part_<p>_*, so a run that is cut off resumes.
    Writes <out>/cache/<p>.npy and returns (number of eigentuples, largest residual)."""
    from multiprocessing import Pool
    os.makedirs(os.path.join(out, "cache"), exist_ok=True)
    ck = os.path.join(out, "cache", "part_%d" % p)
    if os.path.exists(ck + "_graph.npz"):
        z = np.load(ck + "_graph.npz"); pre = (z["codes"], int(z["a"]), {l: z["nb%d" % l] for l in ELLS if l != p})
    else:
        with Pool(jobs) as pool:                   # the pool is closed before the eigen-solver needs the memory
            pre = graph(p, pool)
        np.savez(ck + "_graph.tmp.npz", codes=pre[0], a=pre[1], **{"nb%d" % l: v for l, v in pre[2].items()})
        os.replace(ck + "_graph.tmp.npz", ck + "_graph.npz")
    X, resid = eigentuples(p, log=log, pre=pre, ckpt=ck)
    np.save(cache_path(out, p), X.astype("<f4"))
    return len(X), resid

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--dense", type=int, default=3000, help="every prime up to this bound")
    ap.add_argument("--max", type=int, default=100000, help="largest p of the log-spaced set")
    ap.add_argument("--nlarge", type=int, default=30, help="number of log-spaced primes above --dense")
    ap.add_argument("--extra", default="", help="further primes, comma separated (rounded to the next prime)")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    extra = [int(x) for x in a.extra.split(",") if x]
    allp = primes_upto(max([a.max] + extra) + 1000)
    ps = [p for p in allp if 11 <= p <= a.dense and genus_dim(p) >= 1]
    if a.max > a.dense and a.nlarge > 0:
        for i in range(1, a.nlarge + 1):
            x = a.dense * (a.max / a.dense) ** (i / a.nlarge)
            ps.append(min((q for q in allp if q > a.dense), key=lambda q: abs(q - x)))
    ps += [min(q for q in allp if q >= x) for x in extra]
    ps = sorted(set(ps))
    os.makedirs(os.path.join(a.out, "cache"), exist_ok=True)

    write = lambda done: write_bundle(a.out, done, a.dense)

    from multiprocessing import Pool
    todo = [p for p in ps if not os.path.exists(cache_path(a.out, p))]
    small = [p for p in todo if p < BIG][::-1]; big = [p for p in todo if p >= BIG]
    if small:
        with Pool(a.jobs) as pool:
            for k, (p, s, resid, dt) in enumerate(pool.imap_unordered(work_small, [(p, a.out) for p in small])):
                print("p=%d s=%d resid=%.1e %.1fs (%d/%d)" % (p, s, resid, dt, k + 1, len(small)), flush=True)
    write([p for p in ps if os.path.exists(cache_path(a.out, p))])
    for p in big:
        t = time.time()
        n, resid = run_big(p, a.out, a.jobs)
        print("p=%d s=%d resid=%.1e %.1fs" % (p, n, resid, time.time() - t), flush=True)
        write([q for q in ps if os.path.exists(cache_path(a.out, q))])
    print("done")
