# scripts/e2_a4_tune.py
# Deviation 8: fix the parameters of the two milder A4 attacks on PILOT photos only (the first 6 of the 20 adaptive
# pilot photos), target thief dE about 1.5-2, then freeze them (docs/e2_a4_params.md). Nothing else is tuned.
#   weak NL-means: cv2.fastNlMeansDenoisingColored(h = hColor = H, 5, 15), H from CANDIDATES
#   img2img 0.05: SD 1.5 img2img strength 0.05 (given), only measured
# dE = thief output (denoised/regenerated estimate of C marked by the thief, 1x and 2x, the four systems) vs the clean original.
# Run: python scripts/e2_a4_tune.py   -> docs/e2_a4_params.md

import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
from PIL import Image

from src import owner_forensics as of
from src import modern_attacks as ma

TMP = tempfile.mkdtemp(prefix="a4_tune_")
manifest = list(csv.DictReader(open("data_manifests/owner_forensics_e2pos.csv")))
pilot = sorted(int(i) for i in np.random.default_rng(4242).permutation(len(manifest))[0:20])[:6]
CANDIDATES = (0.75, 1.0, 1.5, 2.0)
victim = of.load_system("ours_v3")
thieves = [of.load_system(n) for n in of.SYSTEMS]


def via_file(fn, arr, **kw):
    a, b = f"{TMP}/in.png", f"{TMP}/out.png"
    Image.fromarray(arr).save(a, format="PNG")
    fn(a, b, **kw)
    return np.asarray(Image.open(b).convert("RGB"))


attacks = {f"nlmeans_h{h}": (lambda h: lambda a: cv2.fastNlMeansDenoisingColored(a, None, h, h, 5, 15))(h) for h in CANDIDATES}
attacks["nlmeans_h3 (pilot, strong)"] = lambda a: cv2.fastNlMeansDenoisingColored(a, None, 3, 3, 5, 15)
attacks["img2img0.05"] = lambda a: via_file(ma.img2img, a, strength=0.05)

res = {k: {"est": [], "thief": []} for k in attacks}
for idx in pilot:
    meta = manifest[idx]
    O = np.asarray(Image.open(f"data/owner_forensics/e2pos/{meta['file']}").convert("RGB"))
    C = victim.mark(O, victim.message(idx))
    for name, fn in attacks.items():
        est = fn(C)
        if est.shape != O.shape:
            est = cv2.resize(est, (O.shape[1], O.shape[0]), interpolation=cv2.INTER_AREA)
        res[name]["est"].append(of.delta_e(O, est))
        for T in thieves:
            for lv in (1.0, 2.0):
                res[name]["thief"].append(of.delta_e(O, T.mark(est, T.thief_message(idx), lv)))
    print("photo", idx, {k: round(v["est"][-1], 2) for k, v in res.items()}, flush=True)

L = ["# E2 A4 parameters (deviation 8, fixed on pilot photos only)", "",
     f"Pilot photos (manifest indices): {pilot}. dE = CIEDE2000 mean vs the clean original; 'thief output' = the estimate of C marked by "
     "each of the four systems at 1x and 2x (mean over 6 photos x 4 systems x 2 strengths).", "",
     "| attack | dE of the estimate alone | dE of the thief output (mean) | min / max over thief systems and strengths |", "|---|---|---|---|"]
for k, v in res.items():
    t = np.array(v["thief"])
    L.append(f"| {k} | {np.mean(v['est']):.2f} | {t.mean():.2f} | {t.min():.2f} / {t.max():.2f} |")
means = {k: np.mean(v["thief"]) for k, v in res.items() if k.startswith("nlmeans_h") and "strong" not in k}
H = min(means, key=lambda k: abs(means[k] - 1.75))          # closest to the middle of the 1.5-2 target
L += ["", f"**Chosen weak NL-means: `{H}`** (thief output dE {means[H]:.2f}, target 1.5-2; closest candidate to 1.75). "
      "Frozen: strong NL-means stays h = hColor = 3 (pilot), SD VAE and img2img 0.1 / 0.2 unchanged, img2img 0.05 as given "
      "(its dE is whatever the 512 px round trip costs; reported, not tuned). img2img 0.3 is dropped from E2."]
open("docs/e2_a4_params.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
