# scripts/adaptive_pilot_report.py
# Adaptive-attack pilot (tests/test_owner_adaptive.py, output/owner_forensics/adaptive_pilot/{a1,a2,a4}_<victim>.csv,
# 20 photos per victim): per attack, victim and cell the cases restored by any defence and by each defence on its own.
# Intervals: photo-level cluster bootstrap (src.stats.photo_boot_ci). Run: python scripts/adaptive_pilot_report.py
# -> output/thesis/adaptive_pilot.md

import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.stats import photo_boot_str

D = "output/owner_forensics/adaptive_pilot"
OUT = "output/thesis/adaptive_pilot.md"
V = ("ours_v3", "trustmark", "wam", "videoseal")


def load(a, v):
    p = f"{D}/{a}_{v}.csv"
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def s(rows, k):
    return sum(int(r[k] or 0) for r in rows)


def cell(rows):
    n = len(rows)
    tr = s(rows, "thief_read")
    return (f"{s(rows, 'restored')}/{n} | {s(rows, 'informed')} | {s(rows, 'peel_ok')} | {s(rows, 'order_read')}/{tr} | "
            f"{s(rows, 'order_claim')} | {s(rows, 'restored_rob')}")


def by_photo(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["image"]].append(int(r["restored"]))
    return d


HEAD = "| restored | informed | peel-off | order proof, read (of thief message readable) | order proof, claim | restored incl. tolerant order proof |"
SEP = "---|---|---|---|---|---|"
L = ["# Adaptive-attack pilot (E1 pilot photos, 20 per victim)", "",
     "Defences: informed (z >= 4), peel-off, order proof with the presence gate (deviation 5; z >= 4); restored = any of them "
     "(order proof: read variant). Every cell is shown, none dropped. Photo-level bootstrap intervals; `n` counts cases "
     "(20 photos x thief systems x strengths x variants). Regenerate: `python scripts/adaptive_pilot_report.py`.", ""]

# ---- A1
L += ["## A1. Post-processing after the thief re-marks (thief 1x and 2x; JPEG 90/70/50, resize 0.75, 3 % crop, screenshot)", "",
      "| Victim | cases | restored (photo bootstrap) |", "|---|---|---|"]
for v in V:
    rows = load("a1", v)
    if rows:
        L.append(f"| {v} | {len(rows)} | {photo_boot_str(by_photo(rows))} |")
L += ["", "Per victim x thief x strength (pooled over the six post-processing variants, 120 cases per row):", "",
      "| Victim | thief | strength | " + HEAD.lstrip("| "), "|---|---|---|" + SEP]
for v in V:
    rows = load("a1", v)
    g = defaultdict(list)
    for r in rows:
        g[(r["thief"], r["level"])].append(r)
    for (t, lv), rs in sorted(g.items()):
        L.append(f"| {v} | {t} | {lv}x | {cell(rs)} |")
L += ["", "Per post-processing variant (pooled over thieves and strengths, 160 cases per row):", "",
      "| Victim | variant | " + HEAD.lstrip("| "), "|---|---|" + SEP]
for v in V:
    g = defaultdict(list)
    for r in load("a1", v):
        g[r["variant"]].append(r)
    for k, rs in sorted(g.items()):
        L.append(f"| {v} | {k} | {cell(rs)} |")

# ---- A2
L += ["", "## A2. Unknown thief strength (0.5-3x, clean / JPEG 70) and other TrustMark variants (B, C, P)", "",
      "| Victim | cases | restored (photo bootstrap) |", "|---|---|---|"]
for v in V:
    rows = load("a2", v)
    if rows:
        L.append(f"| {v} | {len(rows)} | {photo_boot_str(by_photo(rows))} |")
L += ["", "Per cell (random strength: thief system; variants: TrustMark B/C/P as thief, defender regenerates with the default Q "
      "model or sweeps all variants):", "", "| Victim | thief | attack | defender | cases | " + HEAD.lstrip("| "), "|---|---|---|---|---|" + SEP]
for v in V:
    g = defaultdict(list)
    for r in load("a2", v):
        g[(r["thief"], r["variant"].split("|")[0], r["defender"])].append(r)
    for (t, a, dfn), rs in sorted(g.items()):
        L.append(f"| {v} | {t} | {a} | {dfn} | {len(rs)} | {cell(rs)} |")

# ---- A4
L += ["", "## A4. Estimated original (thief denoises / regenerates C, then re-marks that estimate)", "",
      "`on_copy` = the estimate is made from our copy C (our mark may survive); `on_original` = made from the clean original "
      "(control: nothing of ours is present, no defence may fire). dE = thief output vs the clean original (CIEDE2000, mean); "
      "the pre-registered budget is dE <= 2.", "",
      "| Victim | estimate | source | cases | dE (mean) | " + HEAD.lstrip("| "), "|---|---|---|---|---|" + SEP]
for v in V:
    g = defaultdict(list)
    for r in load("a4", v):
        g[r["variant"]].append(r)
    for k, rs in sorted(g.items(), key=lambda kv: (kv[0].split("|")[1], kv[0])):
        dE = np.nanmean([float(r["dE_O"]) if r["dE_O"] else np.nan for r in rs])
        est, src = k.split("|")
        L.append(f"| {v} | {est} | {src} | {len(rs)} | {dE:.1f} | {cell(rs)} |")
fires = [(v, r) for v in V for r in load("a4", v) if r["variant"].endswith("on_original") and r["restored"] == "1"]
L += ["", f"**Control cases that fired: {len(fires)} of {sum(len([r for r in load('a4', v) if r['variant'].endswith('on_original')]) for v in V)}.**", ""]
for v, r in fires:
    L.append(f"- {v}, {r['variant']}, photo {r['image']}, thief {r['thief']} {r['level']}x, dE {r['dE_O']}: informed z {r['informed_z']}, "
             f"peel {r['peel_ok']}, order z {r['order_read_z']} (read) / {r['order_claim_z']} (claim).")
open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L))
print("->", OUT)
