"""Ramanujan cutoffs from data/ramanujan_p15000.json (written by check_ramanujan.py).

    python3 ramanujan_cutoffs.py [../data/ramanujan_p15000.json]

G_p(L) is Ramanujan when every non-trivial eigenvalue has absolute value at most R_L = 2 sqrt(d_L - 1),
with d_L = sum_{l in L} (l + 1). For each L this prints d_L, R_L, 2 b_L = 2 sum sqrt(l), the first prime p
that is not Ramanujan, the last p that is, and how many are, among the primes in the file.
The explicit bound N_L in the paper's table (number TBD) is not computed here.
"""
import json, math, os, sys

SETS = {"L4": [2, 3], "L5": [2, 5], "L6": [3, 5], "L7": [2, 3, 5]}
TOL = 1e-9          # an eigenvalue within TOL of R_L counts as Ramanujan

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data", "ramanujan_p15000.json")
    res = {int(p): v for p, v in json.load(open(path)).items()}
    P = sorted(res)
    print("%d primes, %d .. %d" % (len(P), P[0], P[-1]))
    print("L,d_L,R_L,2b_L,first_p_not_Ramanujan,last_Ramanujan_p,number_of_Ramanujan_p")
    for k, L in SETS.items():
        d = sum(l + 1 for l in L); R = 2 * math.sqrt(d - 1); b2 = 2 * sum(math.sqrt(l) for l in L)
        ram = [p for p in P if p not in L and res[p][k] <= R + TOL]
        non = [p for p in P if p not in L and res[p][k] > R + TOL]
        print("%s,%d,%.3f,%.3f,%d,%d,%d" % ("-".join(map(str, L)), d, R, b2, non[0], ram[-1], len(ram)))
