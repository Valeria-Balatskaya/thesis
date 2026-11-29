# scripts/diag_order_tail.py
# Diagnosis of the WAM-thief tail in the E2 ours_v3 nulls (docs, Deviation 11 proposal). Re-runs the order proof on a
# FEW named photos (<= 5) and prints every ingredient: bit errors of the WAM read, fitted vs true thief strength,
# t of our copy vs t of the 49 decoys (mean, sd, skew, excess kurtosis, rank), presence a(m) vs decoy messages, dE.
#   python scripts/diag_order_tail.py 1061 266 ...        (E2 null manifest indices; level and post-processing from the CSV)
import csv, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from PIL import Image
from scipy import stats
from src import owner_forensics as of

IDX = [int(a) for a in sys.argv[1:]]
assert len(IDX) <= 5, "at most 5 photos while a chain is running"
man = list(csv.DictReader(open("data_manifests/owner_forensics_e2null.csv")))
rows = {(int(r["image"])): r for r in csv.DictReader(open("output/owner_forensics/e2_null/ours_v3.csv")) if r["case"] == "thief_wam"}
victim, T = of.load_system("ours_v3"), of.load_system("wam")
systems = of.defender_systems()
out = []
for idx in IDX:
    O = np.asarray(Image.open(f"data/owner_forensics/e2null/{man[idx]['file']}").convert("RGB"))
    lv, post = float(rows[idx]["level"]), rows[idx]["post"]
    case = of.Case(victim, idx, O, systems)
    m = T.thief_message(idx)
    S = T.mark(O, m, lv)
    S = S if post == "clean" else of.jpeg(S)
    bank = case.bank(T, m)
    ts, a = bank.ts(S)
    t, null = ts[0], np.array(ts[1:])
    z = (t - null.mean()) / null.std(ddof=1)
    # presence
    pres = case.presence(T, m, S)
    read = T.foreign_read(S)
    err = None if read is None else int((np.asarray(read) != np.asarray(m)).sum())
    ev = case.evidence(S, thief_claim=(T, m))
    # dE of the thief's output against the clean original (whole image)
    dE = of.delta_e(O, S)
    d = dict(idx=idx, file=man[idx]["file"], level=lv, post=post, bit_errors=err, fitted_a=round(a, 3), t_true=round(t, 4),
             decoy_t_mean=round(float(null.mean()), 4), decoy_t_sd=round(float(null.std(ddof=1)), 4),
             decoy_skew=round(float(stats.skew(null)), 2), decoy_exkurt=round(float(stats.kurtosis(null)), 2),
             decoy_shapiro_p=round(float(stats.shapiro(null).pvalue), 3), rank_of_true=int((null >= t).sum()) + 1,
             z_order=round(float(z), 2), z_pres=round(pres, 2), z_gated=ev.order_claim_z, n_marks=len(ev.marks), dE=round(dE, 2))
    print(d, flush=True)
    out.append(d)
    np.save(f"output/owner_forensics/diag/ts_{idx}.npy", np.array(ts))
