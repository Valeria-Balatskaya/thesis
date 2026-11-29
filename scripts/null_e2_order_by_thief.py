# scripts/null_e2_order_by_thief.py
# Order-proof null tests of one E2 victim, by thief system (log-only, no model runs):
# counts per thief x strength x post-processing, mean/SD/max z, number >= 3 and >= 4 vs the t(49) expectation (Poisson
# p for the observed tail), and a QQ plot per thief system against t(49).
#   python scripts/null_e2_order_by_thief.py [victim]        -> output/thesis/null_e2_order_<victim>.md / .png
import csv, os, sys, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

VICTIM = sys.argv[1] if len(sys.argv) > 1 else "ours_v3"
rows = list(csv.DictReader(open(f"output/owner_forensics/e2_null/{VICTIM}.csv")))
DF = 49                      # 50 decoys -> t(49)
THIEVES = ["ours_v3", "trustmark_Q", "videoseal", "wam"]
cases = [r for r in rows if r["case"].startswith("thief_")]       # the thief marked the leaked original: order-proof tests
Z = collections.defaultdict(list)     # thief -> z of the claim variant (gated), one per photo
RAW = collections.defaultdict(list)
for r in cases:
    t = r["thief"]
    for part in r["z_all"].split(";"):
        if part.startswith("order_claim"):
            _, n, z, raw = part.split(":")
            Z[t].append((float(z), float(raw), r["level"], r["post"], r["image"]))
L = [f"# E2 null, order proof by thief system (victim {VICTIM})", "",
     f"Log-only. {len({r['image'] for r in cases})} photos; one claim-variant test per photo and thief system (the read variant "
     "repeats the same test whenever the thief's own decoder reads the claimed message). z is the registered statistic "
     "(order z against 50 decoy copies, gated by the presence test); 'raw' is without the gate. Expected counts use the t(49) "
     f"tail (P(t>3) = {stats.t.sf(3, DF):.2e}, P(t>4) = {stats.t.sf(4, DF):.2e}); the Poisson p is for 'at least as many'.", "",
     "| Thief | tests | mean z | SD z | max z | >= 3 (exp.) | Poisson p | >= 4 (exp.) | Poisson p |", "|---|---|---|---|---|---|---|---|---|"]
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
for a, t in zip(ax, THIEVES):
    z = np.array([x[0] for x in Z[t]])
    n = len(z)
    k3, k4 = int((z >= 3).sum()), int((z >= 4).sum())
    e3, e4 = n * stats.t.sf(3, DF), n * stats.t.sf(4, DF)
    L.append(f"| {t} | {n} | {z.mean():.2f} | {z.std(ddof=1):.2f} | {z.max():.2f} | {k3} ({e3:.1f}) | {stats.poisson.sf(k3 - 1, e3):.3f} | "
             f"{k4} ({e4:.2f}) | {stats.poisson.sf(k4 - 1, e4):.4f} |")
    q = (np.arange(1, n + 1) - 0.5) / n
    a.plot(stats.t.ppf(q, DF), np.sort(z), ".", ms=3, color="#2a6fb0")
    a.plot([-4, 5], [-4, 5], color="#888", lw=1)
    a.axhline(4, color="#b03a2e", lw=0.8, ls=":")
    a.set_title(f"{t} (n={n})", fontsize=10)
    a.set_xlabel("t(49) quantile")
ax[0].set_ylabel("observed z (order proof)")
fig.suptitle(f"Order-proof nulls, victim {VICTIM}: observed z vs t(49); dotted line = threshold 4", fontsize=10)
fig.tight_layout()
os.makedirs("output/thesis", exist_ok=True)
fig.savefig(f"output/thesis/null_e2_order_{VICTIM}.png", dpi=150)

L += ["", "## Counts per thief x strength x post-processing (tests, tail count >= 3 in brackets)", "",
      "| Thief | " + " | ".join(f"{lv}x {p}" for lv in ("1.0", "1.5", "2.0", "3.0") for p in ("clean", "jpeg70")) + " |", "|---|" + "---|" * 8]
for t in THIEVES:
    c = collections.Counter(); c3 = collections.Counter()
    for z, raw, lv, p, im in Z[t]:
        c[(lv, p)] += 1; c3[(lv, p)] += z >= 3
    L.append(f"| {t} | " + " | ".join(f"{c[(lv, p)]} ({c3[(lv, p)]})" for lv in ("1.0", "1.5", "2.0", "3.0") for p in ("clean", "jpeg70")) + " |")
L += ["", "## Tests with z >= 3", "", "| Thief | photo | strength | post | z (gated) | z (raw) |", "|---|---|---|---|---|---|"]
for t in THIEVES:
    for z, raw, lv, p, im in sorted(Z[t], reverse=True):
        if z >= 3:
            L.append(f"| {t} | {im} | {lv} | {p} | {z:.2f} | {raw:.2f} |")
open(f"output/thesis/null_e2_order_{VICTIM}.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
