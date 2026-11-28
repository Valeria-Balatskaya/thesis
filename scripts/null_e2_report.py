# scripts/null_e2_report.py
# E2 nulls (output/owner_forensics/e2_null/<victim>.csv from tests/test_owner_checks.py MODE=null ORDER=seeded, 1,000 photos
# x 6 tests per victim, final defence): criterion C2 and the secondary calibration analysis of deviation 6.
#   - C2 as registered: false claims = photos where ANY defence fires; Wilson 95 % upper bound (<= 0.5 % to pass)
#   - per-test and per-photo false-claim rates with Wilson upper bounds
#   - observed vs expected number of z >= 4 under t(49) (D = 50 decoys), Poisson tail
#   - QQ plot of all null z against t(49); mean / SD / max / counts above 3 and 4
# z values counted: informed (not the clean original: S = O has no change to correlate), order proof read (one per mark read,
# including every extra TrustMark variant mark), order proof claim; raw = the order z before the presence gate, gated = min with
# the presence z (what decides). Run: python scripts/null_e2_report.py [DIR]   -> output/thesis/null_e2.md, null_e2_qq.png

import csv
import os
import sys

import numpy as np
from scipy import stats as sps

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.stats import wilson

D = sys.argv[1] if len(sys.argv) > 1 else "output/owner_forensics/e2_null"
OUT, FIG = "output/thesis/null_e2.md", "output/thesis/null_e2_qq.png"
V = ("ours_v3", "trustmark", "wam", "videoseal")
DF = 50
P4 = float(sps.t.sf(4, DF))
P3 = float(sps.t.sf(3, DF))


def rows_of(v):
    p = f"{D}/{v}.csv"
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def parse(r):
    """-> list of (kind, system, gated z, raw z) of this case; informed of the clean original (S = O) is dropped."""
    out = []
    for t in r["z_all"].split(";") if r.get("z_all") else []:
        k, n, z, raw = t.split(":")
        if k == "informed" and r["case"] == "clean":
            continue
        out.append((k, n, float(z), float(raw)))
    return out


def fired(r):
    return bool(int(r["informed"]) or int(r["peel_ok"]) or int(r["order_read"]) or int(r["order_claim"]))


L = ["# E2 null: false claims and calibration (criterion C2, deviations 6 and 7)", "",
     "Final defence (TrustMark Q/B/C/P sweep). Per photo 6 tests: the thief (each of the four systems, random strength 1/1.5/2/3x, clean or "
     "JPEG q70) marks the leaked clean original; an unrelated photo marked by a random thief; the clean original. Nothing here carries the "
     "owner's mark, so no defence may claim. Threshold z >= 4, D = 50 decoys (the app uses 500: 3.7e-5 per test). "
     f"Under t(49): P(z >= 4) = {P4:.2e}, P(z >= 3) = {P3:.2e}. Regenerate: `python scripts/null_e2_report.py`.", ""]
L += ["## 1. C2 as registered, and rates per photo and per test", "",
      "| Victim | photos | tests (z values compared) | cases | **photos with a false claim** | Wilson 95 % upper bound (photos) | "
      "C2 (<= 0.5 %) | tests with z >= 4 (gated) | per-test rate, upper bound | peel-off fired (cases) |", "|---|---|---|---|---|---|---|---|---|---|"]
allz = {"informed": [], "order (raw, read + claim)": []}
detail = {}
n_all_tests = 0
n_all_ge4 = 0
for v in V:
    rows = rows_of(v)
    if not rows:
        L.append(f"| {v} | not run | | | | | | | | |")
        continue
    ph = {}
    for r in rows:
        ph[r["image"]] = ph.get(r["image"], False) or fired(r)
    k, n = sum(ph.values()), len(ph)
    zs = [(r, z) for r in rows for z in parse(r)]
    nt = len(zs)
    ge4 = sum(1 for _, z in zs if z[2] >= 4)
    n_all_tests += nt
    n_all_ge4 += ge4
    pk = sum(1 for r in rows if int(r["peel_ok"]))
    detail[v] = (rows, zs, ph)
    for _, (kd, nm, g, raw) in zs:
        allz["informed" if kd == "informed" else "order (raw, read + claim)"].append((v, raw))
    ub = 100 * wilson(k, n)[1]
    L.append(f"| {v} | {n}{'' if n >= 1000 else ' (unfinished)'} | {nt} | {len(rows)} | {k}/{n} | {ub:.2f} % | "
             f"{('PASS' if ub <= 0.5 else 'FAIL') if n >= 1000 else 'n/a (< 1,000 photos)'} | {ge4} | {100 * wilson(ge4, nt)[1]:.3f} % | {pk} |")
L += ["", "Pass needs 0 false claims at n = 1,000 (upper bound 0.38 %); one false claim gives 0.56 % and fails. See section 2 for what to expect "
      "by chance.", ""]

L += ["## 2. Observed vs expected number of z >= 4 under t(49)", "",
      "| Victim | tests | expected z >= 4 | observed (gated) | Poisson P(X >= observed) | P(no false claim by chance) | expected z >= 3 | observed z >= 3 (raw / informed) |",
      "|---|---|---|---|---|---|---|---|"]
for v, (rows, zs, ph) in detail.items():
    nt = len(zs)
    e4 = nt * P4
    o4 = sum(1 for _, z in zs if z[2] >= 4)
    o3 = sum(1 for _, z in zs if z[3] >= 3)
    L.append(f"| {v} | {nt} | {e4:.2f} | {o4} | {sps.poisson.sf(o4 - 1, e4):.3f} | {np.exp(-e4):.2f} | {nt * P3:.1f} | {o3} |")
if n_all_tests:
    e4 = n_all_tests * P4
    L.append(f"| all | {n_all_tests} | {e4:.2f} | {n_all_ge4} | {sps.poisson.sf(n_all_ge4 - 1, e4):.3f} | {np.exp(-e4):.3f} | | |")
L.append("")

L += ["## 3. Distribution of the null z values", "", "| Statistic | Victim | n | mean | SD | max | > 3 | > 4 |", "|---|---|---|---|---|---|---|---|"]
for name, vals in allz.items():
    for v in V:
        z = np.array([x for vv, x in vals if vv == v])
        if len(z):
            L.append(f"| {name} | {v} | {len(z)} | {z.mean():.2f} | {z.std(ddof=1):.2f} | {z.max():.2f} | {(z > 3).sum()} | {(z > 4).sum()} |")
    z = np.array([x for _, x in vals])
    if len(z):
        L.append(f"| {name} | all | {len(z)} | {z.mean():.2f} | {z.std(ddof=1):.2f} | {z.max():.2f} | {(z > 3).sum()} | {(z > 4).sum()} |")
L.append("")

L += ["## 4. Every false claim and every z >= 4", ""]
any_fc = False
for v, (rows, zs, ph) in detail.items():
    for r in rows:
        zz = [z for z in parse(r) if z[2] >= 4]
        if fired(r) or zz:
            any_fc = True
            L.append(f"- {v}, photo {r['image']}, case {r['case']}, thief {r['thief']} {r['level']}x {r['post']}: informed {r['informed']} (z {r['informed_z']}), "
                     f"peel {r['peel_ok']}, order read {r['order_read']} (z {r['order_read_z']}), claim {r['order_claim']} (z {r['order_claim_z']}); "
                     f"z >= 4: {'; '.join(f'{k} {n} {g:.2f} (raw {raw:.2f})' for k, n, g, raw in zz) or '-'}")
if not any_fc:
    L.append("None.")
L.append("")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

cols = {"ours_v3": "#1b9e77", "trustmark": "#d95f02", "wam": "#7570b3", "videoseal": "#e7298a"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
for ax, (name, vals) in zip(axes, allz.items()):
    top = 4.5
    for v in V:
        z = np.sort([x for vv, x in vals if vv == v])
        if len(z) == 0:
            continue
        q = sps.t.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z), DF)
        ax.plot(q, z, ".", ms=2.5, color=cols[v], alpha=.7, label=f"{v} (n={len(z)})")
        top = max(top, float(z.max()) + .4)
    ax.plot([-4.5, 4.5], [-4.5, 4.5], "k-", lw=1)
    ax.axhline(4, color="r", ls="--", lw=1)
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, top)
    ax.set_xlabel("t(49) quantile")
    ax.set_ylabel("null z")
    ax.set_title(name)
    ax.legend(fontsize=8, loc="upper left")
fig.suptitle("E2 nulls: observed null z against t(49); red = threshold 4", fontsize=10)
fig.tight_layout()
os.makedirs("output/thesis", exist_ok=True)
fig.savefig(FIG, dpi=150)
L += ["## 5. QQ plot against t(49)", "", f"![QQ plot]({os.path.basename(FIG)}) (`{FIG}`)", ""]
open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print("->", OUT, FIG)
