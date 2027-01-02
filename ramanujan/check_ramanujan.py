"""Largest non-trivial |eigenvalue| of G_p(L) for every prime 11 <= p <= HI with s(p,2) >= 1, for
L_4 = {2,3}, L_5 = {2,5}, L_6 = {3,5}, L_7 = {2,3,5} (dense eigenvalues; a few minutes for HI = 15000 on 4 cores).

    python3 check_ramanujan.py 15000 ../data/ramanujan_p15000.json

Then ramanujan_cutoffs.py prints Table 1 of the paper, where these sets are called L_1, ..., L_4.
"""
import sys, os, json, math, itertools, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harvest"))
import numpy as np
import compute_spectra as cs
SETS = {'L4': [2, 3], 'L5': [2, 5], 'L6': [3, 5], 'L7': [2, 3, 5]}
def one(p):
    codes, a, nb = cs.graph(p, None, [2, 3, 5]); n = len(codes); assert n == cs.genus_dim(p) + 1
    aut = np.where(codes == 0, 6.0, np.where(codes == 1728 % p, 4.0, 2.0)); d = np.sqrt(1.0 / aut)
    A = {}
    for l in (2, 3, 5):
        M = np.zeros((n, n)); np.add.at(M, (np.repeat(np.arange(n), l + 1), nb[l].ravel()), 1.0)
        S = d[:, None] * M / d[None, :]; assert np.allclose(S, S.T), (p, l); A[l] = S
    out = {}
    for k, L in SETS.items():
        ev = np.linalg.eigvalsh(sum(A[l] for l in L)); dL = sum(l + 1 for l in L)
        assert abs(ev[-1] - dL) < 1e-8, (p, k); nt = ev[:-1]
        out[k] = float(np.max(np.abs(nt))) if len(nt) else None
    return p, out
if __name__ == '__main__':
    from multiprocessing import Pool
    hi = int(sys.argv[1]); P = [p for p in cs.primes_upto(hi) if p >= 11 and cs.genus_dim(p) >= 1]
    t = time.time(); res = {}
    with Pool(4) as pool:
        for i, (p, o) in enumerate(pool.imap_unordered(one, P[::-1], chunksize=4)):
            res[p] = o
            if i % 200 == 0: print(i, len(P), p, round(time.time() - t), flush=True)
    json.dump({str(p): res[p] for p in sorted(res)}, open(sys.argv[2], 'w'))
    print('done', len(res), round(time.time() - t), flush=True)
