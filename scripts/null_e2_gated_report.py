# scripts/null_e2_gated_report.py
# Deviation 11: false claims in the nulls under the REGISTERED rule (z >= 4, informed / peel-off / order) next to the
# GATED rule (order proof also needs t >= T_MIN = 0.25). t comes from <victim>_t.csv (logged) and <victim>_t_fill.csv
# (recomputed for tests with z >= 3 that were run before t was logged). Also lists t for every null test with z >= 3.
#   python scripts/null_e2_gated_report.py [dir ...]       default: e2_null  (fresh: output/owner_forensics/e2_fresh)
# -> output/thesis/null_gated_<dirname>.md
import csv, os, sys, collections
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src import owner_forensics as of
from src.stats import wilson

DIRS = sys.argv[1:] or ["output/owner_forensics/e2_null"]
for D in DIRS:
    L = [f"# Nulls, registered rule vs gated rule (t >= {of.T_MIN}): {D}", "",
         "Per photo: a false claim = any case of the photo fires informed, peel-off or the order proof. The gate only touches the order "
         "proof. Order tests counted once per case (read and claim are the same test when the thief's decoder reads the claimed message; the "
         "larger z of the two is used).", "",
         "| Victim | photos | registered: photos with a false claim | upper 95 % | gated: photos | upper 95 % | order tests z >= 4 registered / gated | order tests z >= 3 | z >= 3 without t |",
         "|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for fn in sorted(os.listdir(D)):
        if not fn.endswith(".csv") or fn.endswith("_t.csv") or fn.endswith("_t_fill.csv"):
            continue
        v = fn[:-4]
        rows = list(csv.DictReader(open(f"{D}/{fn}")))
        T = {}
        for suf in ("_t.csv", "_t_fill.csv"):
            p = f"{D}/{v}{suf}"
            if os.path.exists(p):
                for r in csv.DictReader(open(p)):
                    T[(r["image"], r["case"], r["thief"], r["level"], r["post"])] = r
        photos, reg, gat = set(), set(), set()
        n4r = n4g = n3 = n3_missing = 0
        z = lambda x: float(x) if x not in ("", None) else -9.0
        for r in rows:
            photos.add(r["image"])
            k = (r["image"], r["case"], r["thief"], r["level"], r["post"])
            oz = max(z(r["order_read_z"]), z(r["order_claim_z"]))
            other = r["informed"] == "1" or r["peel_ok"] == "1"
            t = T.get(k)
            tv = None
            if t is not None:
                ts = [float(t[c]) for c in ("order_read_t", "order_claim_t") if t[c] != ""]
                tv = max(ts) if ts else None
            if other:
                reg.add(r["image"]); gat.add(r["image"])
            if oz >= 4:
                n4r += 1; reg.add(r["image"])
                ok = tv is not None and of.order_gate(oz, tv)
                if ok:
                    n4g += 1; gat.add(r["image"])
            if oz >= 3 and r["case"].startswith("thief_"):
                n3 += 1
                n3_missing += tv is None
                detail.append((v, r["image"], r["thief"], r["level"], r["post"], oz, None if tv is None else tv,
                               "registered claim" if oz >= 4 else "", "gated claim" if oz >= 4 and tv is not None and of.order_gate(oz, tv) else ""))
        n = len(photos)
        lo_r, hi_r = wilson(len(reg), n)
        lo_g, hi_g = wilson(len(gat), n)
        L.append(f"| {v} | {n} | {len(reg)} | {100 * hi_r:.2f} % | {len(gat)} | {100 * hi_g:.2f} % | {n4r} / {n4g} | {n3} | {n3_missing} |")
    L += ["", "## t of every null order-proof test with z >= 3", "",
          "| Victim | photo | thief | strength | post | z (gated by presence) | t (fitted thief strength) | registered | gated |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v, im, th, lv, p, oz, tv, a, b in sorted(detail, key=lambda d: -d[5]):
        L.append(f"| {v} | {im} | {th} | {lv} | {p} | {oz:.2f} | {'n/a (not computed yet)' if tv is None else f'{tv:.4f}'} | {a} | {b} |")
    out = f"output/thesis/null_gated_{os.path.basename(D.rstrip('/'))}.md"
    os.makedirs("output/thesis", exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("->", out)
