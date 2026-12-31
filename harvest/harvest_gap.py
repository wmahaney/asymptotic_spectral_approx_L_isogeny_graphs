"""Overnight harvest of spectral-gap data: extreme eigenvalues of G_p(L) for many primes p.

Runs compute_edge.py (Lanczos, linear in p) prime by prime on a log-spaced schedule, smallest
primes first, so whatever finishes before you stop it is already saved. Every non-empty
L in {2,3,5,7} is done at once for each p; with --ells 2,3,5,7,11 every non-empty subset of
{2,3,5,7,11} (31 sets). Each prime set has its own folder, so the data sets stay apart.

    cd harvest
    python3 harvest_gap.py --hours 9                       # default schedule 1e5 .. 3e7, 80 primes
    python3 harvest_gap.py --hours 9 --lo 1e6 --hi 1e8 --n 30
    python3 harvest_gap.py --dry-run                       # show the schedule and the time estimate
    python3 harvest_gap.py --ells 2,3,5,7,11 --hours 9     # the larger prime set (slower, see COST)
    python3 harvest_gap.py --ells 2,3,5,7,11 --primes 38336587,48989803,50000017,62603407,80000023,100000007 --lowmem
                                                           # exactly these primes (here: those the 4-prime run has above 3e7)

Output: <out>/edge.json (format: see compute_edge.py; default out = ../data/edge/<ells joined by ->/,
e.g. ../data/edge/2-3-5-7/). The run can be
stopped at any time (Ctrl-C) and started again with the same command: finished primes are skipped,
and a half-finished prime resumes from its checkpoint. Checkpoints of finished primes are deleted.
The checkpoints (about 14 bytes per unit of p for 2,3,5,7, more for larger sets) can go on another disk:
    python3 harvest_gap.py --ells 2,3,5,7,11 --ckpt /path/on/another/disk
Only the files g_<p>_* go there; edge.json and harvest.log stay in <out>. Use the same --ckpt when restarting.

Time model (measured 26-27 Dec 2026, 12 threads, --jobs 10): about 1.2e-4 * p seconds per prime,
i.e. 2 min at 1e6, 20 min at 1e7, 3.3 h at 1e8; expect about 10 h at 3e8 and 1.5 days at 1e9.
Memory: without --lowmem each Lanczos worker holds its own sparse matrix (4 workers ran out of 15 GB
at 1e8). With --lowmem (estimate) RAM ~ 7*p + 5*p*lanczos_jobs bytes, e.g. 1e9 with one worker
~ 12 GB, 3e8 with two workers ~ 5 GB. Above 1e8 use --lowmem and --lanczos-jobs 1 or 2.
For a single big prime:  python3 harvest_gap.py --lo 3e8 --hi 3e8 --n 1 --hours 24 --lowmem --lanczos-jobs 1

Needs numpy, scipy, cypari2 (pip install numpy scipy cypari2). This file must sit next to
compute_edge.py and compute_spectra.py.
"""
import argparse, glob, json, math, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ELLS = "2,3,5,7"
# Cost of a prime set relative to 2,3,5,7 (the time model below was measured for that set).
# COST_MEASURED holds ratios timed in one run; other sets use a rough guess from the out-degree and the number of subsets.
COST_MEASURED = {"2,3,5,7,11": 1.0}      # 30 Dec 2026, on the 12-thread PC: 20 primes 6e5..3e7 took 6.7 h, i.e. about 1.2e-4 * p s per prime, the same model as for 2,3,5,7
                                         # (on 4 cores at p = 1000003 it was 2.0 times the 2,3,5,7 run: 172 s against 84 s)
def cost(ells):
    L = sorted(int(v) for v in ells.split(","))
    key = ",".join(map(str, L))
    if key in COST_MEASURED: return COST_MEASURED[key]
    deg = lambda S: sum(l + 1 for l in S)
    return 0.6 * deg(L) / 20.0 + 0.4 * (2 ** len(L) - 1) * deg(L) / (15 * 20.0)
SEC_PER_P = 1.2e-4          # wall seconds per unit of p, measured on a 12-thread desktop with --jobs 10
                            # (graph build + Lanczos; the vertex list is single-threaded, so more cores help little)


def schedule(lo, hi, n):
    """n log-spaced targets in [lo, hi]; compute_edge.py moves each to the next prime."""
    r = (hi / lo) ** (1.0 / max(n - 1, 1))
    return sorted({int(round(lo * r ** i)) for i in range(n)})


def done_primes(path):
    return set(json.load(open(path))["primes"]) if os.path.exists(path) else set()


def next_prime(x):
    def isprime(m):
        if m < 2: return False
        for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
            if m % q == 0: return m == q
        d, s = m - 1, 0
        while d % 2 == 0: d //= 2; s += 1
        for a in (2, 3, 5, 7, 11, 13, 17):           # deterministic for m < 3.4e14
            y = pow(a, d, m)
            if y in (1, m - 1): continue
            for _ in range(s - 1):
                y = y * y % m
                if y == m - 1: break
            else: return False
        return True
    m = x + 1 if x % 2 == 0 else x
    while not isprime(m): m += 2
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=float, default=1e5)
    ap.add_argument("--hi", type=float, default=3e7)
    ap.add_argument("--n", type=int, default=80, help="number of primes in the schedule")
    ap.add_argument("--hours", type=float, default=9.0, help="do not start a prime that would end after this")
    ap.add_argument("--primes", help="comma-separated list of exact primes; replaces the log-spaced schedule (--lo, --hi, --n are ignored)")
    ap.add_argument("--ells", default=DEFAULT_ELLS, help="the primes l; every non-empty subset is done (default %(default)s)")
    ap.add_argument("--out", help="default: ../data/edge/<ells joined by ->/")
    ap.add_argument("--ckpt", help="directory for the intermediate graph files g_<p>_* (default: --out), e.g. a flash drive; "
                                   "edge.json and harvest.log stay in --out")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--lanczos-jobs", type=int, default=3)
    ap.add_argument("--lowmem", action="store_true", help="pass --lowmem to compute_edge.py (needed above about 1e8 on 16 GB)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.ells = ",".join(str(l) for l in sorted(int(v) for v in a.ells.split(",")))
    if not a.out: a.out = os.path.join(HERE, "..", "data", "edge", a.ells.replace(",", "-"))
    os.makedirs(a.out, exist_ok=True)
    if a.ckpt:
        a.ckpt = os.path.abspath(os.path.expanduser(a.ckpt)); os.makedirs(a.ckpt, exist_ok=True)
        probe = os.path.join(a.ckpt, ".write_test"); open(probe, "w").close(); os.remove(probe)     # fail now, not after the first graph
    path = os.path.join(a.out, "edge.json")
    speed = cost(a.ells)
    targets = [int(v) for v in a.primes.split(",")] if a.primes else schedule(a.lo, a.hi, a.n)
    todo = [p for p in (t if a.primes else next_prime(t) for t in sorted(targets)) if p not in done_primes(path)]
    est = [SEC_PER_P * p * speed for p in todo]
    print("%d primes to do, %s .. %s; estimated total %.1f h (budget %.1f h)" % (
        len(todo), todo[0] if todo else "-", todo[-1] if todo else "-", sum(est) / 3600, a.hours), flush=True)
    if a.dry_run:
        for p, e in zip(todo, est): print("  p=%d  ~%.0f s" % (p, e))
        sys.exit(0)
    t0, log = time.time(), open(os.path.join(a.out, "harvest.log"), "a")
    for p, e in zip(todo, est):
        left = a.hours * 3600 - (time.time() - t0)
        if e > left:
            print("stopping: p=%d needs ~%.0f min, %.0f min left in the budget" % (p, e / 60, left / 60), flush=True)
            break
        t = time.time()
        cmd = [sys.executable, os.path.join(HERE, "compute_edge.py"), "--out", a.out, "--primes", str(p), "--ells", a.ells,
               "--jobs", str(a.jobs), "--lanczos-jobs", str(a.lanczos_jobs)] + (["--lowmem"] if a.lowmem else []) + (["--ckpt", a.ckpt] if a.ckpt else [])
        r = subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        msg = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        line = "%s p=%d exit=%d %.0fs  %s" % (time.strftime("%H:%M:%S"), p, r.returncode, time.time() - t, msg)
        print(line, flush=True); log.write(line + "\n"); log.flush()
        if r.returncode != 0:
            log.write(r.stdout + "\n"); print("failed; output kept in harvest.log, moving on", flush=True); continue
        for f in glob.glob(os.path.join(a.ckpt or a.out, "g_%d_*" % p)):     # checkpoints of a finished prime
            os.remove(f)
    print("done: %d primes in %s" % (len(done_primes(path)), path), flush=True)
