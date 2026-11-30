# scripts/null_e2_fill_t.py
# Deviation 11: t of the order proof for the E2 null tests that were run before t was logged (ours_v3, the first ~890
# TrustMark photos). Only tests with gated z >= 3 (read or claim variant) are recomputed: a test below 3 cannot reach
# z >= 4. Writes output/owner_forensics/e2_null/<victim>_t_fill.csv with the columns of <victim>_t.csv. Resumable.
#   python scripts/null_e2_fill_t.py <victim> [max_photos]
import csv, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from PIL import Image
from src import owner_forensics as of

VICTIM = sys.argv[1]
MAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
D = "output/owner_forensics/e2_null"
man = list(csv.DictReader(open("data_manifests/owner_forensics_e2null.csv")))
FIELDS_T = ["image", "case", "thief", "level", "post", "order_read_t", "order_claim_t", "order_scale", "read_gated", "claim_gated"]
fill = f"{D}/{VICTIM}_t_fill.csv"
have = set()
for fn in (f"{D}/{VICTIM}_t.csv", fill):
    if os.path.exists(fn):
        have |= {(r["image"], r["case"], r["thief"], r["level"], r["post"]) for r in csv.DictReader(open(fn))}
key = lambda r: (r["image"], r["case"], r["thief"], r["level"], r["post"])
z = lambda v: float(v) if v not in ("", None) else -9
todo = [r for r in csv.DictReader(open(f"{D}/{VICTIM}.csv"))
        if r["case"].startswith("thief_") and max(z(r["order_read_z"]), z(r["order_claim_z"])) >= 3 and key(r) not in have]
by = {}
for r in todo:
    by.setdefault(int(r["image"]), []).append(r)
print(f"{VICTIM}: {len(todo)} tests with z >= 3 in {len(by)} photos still need t", flush=True)
if not by:
    sys.exit(0)
victim, systems = of.load_system(VICTIM), of.defender_systems()
fh = open(fill, "a", newline="")
w = csv.DictWriter(fh, fieldnames=FIELDS_T)
if os.path.getsize(fill) == 0:
    w.writeheader()
for n, (idx, rs) in enumerate(sorted(by.items())):
    if n >= MAX:
        break
    O = np.asarray(Image.open(f"data/owner_forensics/e2null/{man[idx]['file']}").convert("RGB"))
    case = of.Case(victim, idx, O, systems)
    for r in rs:
        T = of.load_system("trustmark" if r["thief"] in ("trustmark", "trustmark_Q") else r["thief"])
        m = T.thief_message(idx)
        S = T.mark(O, m, float(r["level"]))
        S = S if r["post"] == "clean" else of.jpeg(S)
        ev = case.evidence(S, thief_claim=(T, m))
        w.writerow({"image": idx, "case": r["case"], "thief": r["thief"], "level": r["level"], "post": r["post"],
                    "order_read_t": "" if ev.order_read_t is None else round(ev.order_read_t, 4),
                    "order_claim_t": "" if ev.order_claim_t is None else round(ev.order_claim_t, 4),
                    "order_scale": "" if ev.order_scale is None else round(ev.order_scale, 3),
                    "read_gated": int(ev.order_read_gated), "claim_gated": int(ev.order_claim_gated)})
        fh.flush()
        print(idx, r["thief"], r["level"], r["post"], "z", r["order_claim_z"], "-> recomputed z", None if ev.order_claim_z is None else round(ev.order_claim_z, 2),
              "t", ev.order_claim_t, flush=True)
