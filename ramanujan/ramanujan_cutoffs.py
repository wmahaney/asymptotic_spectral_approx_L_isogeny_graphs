"""Table 1 of the paper (Example 9.1): Ramanujan cutoffs from data/ramanujan_p15000.json (written by check_ramanujan.py).

    python3 ramanujan_cutoffs.py [../data/ramanujan_p15000.json]

G_p(L) is Ramanujan when every non-trivial eigenvalue has absolute value at most R_L = 2 sqrt(d_L - 1),
with d_L = sum_{l in L} (l + 1). For each L this prints d_L, R_L, 2 b_L = 2 sum sqrt(l), the first prime p
that is not Ramanujan, the last p that is, and how many are, among the primes in the file.
The last column is the bound N_L of Corollary 8.3, which needs no data: with I_L' = prod_j [a, 2], a = (R_L + 2 b_L) / (2 b_L),
    N_L = ceil(exp(5 C_3 / (4 mu_L(I_L')))),   C_3 = 36 r 2^r sum_{l in L} l ln(l) / (l + 1),
where mu_L is the joint Kesten-McKay law, a product of the one-variable laws mu_l.
"""
import json, math, os, sys
from scipy.integrate import quad

SETS = {"L4": [2, 3], "L5": [2, 5], "L6": [3, 5], "L7": [2, 3, 5]}
TOL = 1e-9          # an eigenvalue within TOL of R_L counts as Ramanujan

def km_tail(l, a):
    """mu_l([a, 2]) for the l-th Kesten-McKay law on [-2, 2] (x = 2 cos t makes the integrand smooth)."""
    q = (math.sqrt(l) + 1 / math.sqrt(l)) ** 2
    return quad(lambda t: (l + 1) / (2 * math.pi) * (2 * math.sin(t)) ** 2 / (q - 4 * math.cos(t) ** 2), 0, math.acos(a / 2), epsabs=0, epsrel=1e-12)[0]

def log10_N(L):
    r = len(L); b = sum(math.sqrt(l) for l in L); R = 2 * math.sqrt(sum(l + 1 for l in L) - 1)
    C3 = 36 * r * 2 ** r * sum(l * math.log(l) / (l + 1) for l in L)
    return 5 * C3 / (4 * math.prod(km_tail(l, (R + 2 * b) / (2 * b)) for l in L)) / math.log(10)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "data", "ramanujan_p15000.json")
    res = {int(p): v for p, v in json.load(open(path)).items()}
    P = sorted(res)
    print("%d primes, %d .. %d" % (len(P), P[0], P[-1]))
    print("L,d_L,R_L,2b_L,first_p_not_Ramanujan,last_Ramanujan_p,number_of_Ramanujan_p,N_L")
    for k, L in SETS.items():
        d = sum(l + 1 for l in L); R = 2 * math.sqrt(d - 1); b2 = 2 * sum(math.sqrt(l) for l in L)
        ram = [p for p in P if p not in L and res[p][k] <= R + TOL]
        non = [p for p in P if p not in L and res[p][k] > R + TOL]
        print("%s,%d,%.3f,%.3f,%d,%d,%d,%.1fe%d" % ("-".join(map(str, L)), d, R, b2, non[0], ram[-1], len(ram), 10 ** (log10_N(L) % 1), log10_N(L) // 1))
