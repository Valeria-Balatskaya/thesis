# scripts/prepare_owner_forensics_fresh.py
# Deviation 11 (30 Nov 2026): the FRESH null set. 1,000 photos (500 ABO + 500 COCO test2017) used nowhere before: not in
# the v3 training / evaluation manifests, the samples, or the pilot / e2pos / e2null manifests. Different seed from
# scripts/prepare_owner_forensics_data.py. Output: data/owner_forensics/e2fresh/NNNN.png (git-ignored) and
# data_manifests/owner_forensics_e2fresh.csv (committed). Run: python scripts/prepare_owner_forensics_fresh.py (resumable-ish)
import csv, os, random, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import scripts.prepare_owner_forensics_data as P

SEED = P.SEED + 1
N_ABO, N_COCO = 500, 500


def main():
    import io, json, zipfile
    rng = random.Random(SEED)
    used = P.used_names()
    for m in ("pilot", "e2pos", "e2null"):
        used |= {r["name"] for r in csv.DictReader(open(P.MAN / f"owner_forensics_{m}.csv"))}
    abo_keys = P.abo_candidates(rng, N_ABO, used)
    with zipfile.ZipFile(io.BytesIO(P.get(P.COCO_INFO))) as z:
        name = next(f for f in z.namelist() if f.endswith("image_info_test2017.json"))
        coco_files = sorted(i["file_name"] for i in json.loads(z.read(name))["images"])
    coco_files = [f for f in coco_files if f not in used]
    rng.shuffle(coco_files)
    print(f"candidates: ABO {len(abo_keys)}, COCO {len(coco_files)}", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    dest = P.ROOT / "e2fresh"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []

    def accept(src, items, n):
        got = 0
        with ThreadPoolExecutor(12) as ex:
            for start in range(0, len(items), 48):
                chunk = items[start:start + 48]
                tmp = [(nm, url, dest / f"tmp_{src}_{start + k:05d}.png") for k, (nm, url) in enumerate(chunk)]
                sizes = list(ex.map(lambda t: P.save(t[1], t[2]), tmp))
                for (nm, url, path), size in zip(tmp, sizes):
                    if size is None or got >= n:
                        path.unlink(missing_ok=True)
                        continue
                    final = dest / f"{len(rows):04d}.png"
                    path.rename(final)
                    rows.append({"set": "e2fresh", "source": src, "name": nm, "file": final.name, "w": size[0], "h": size[1]})
                    got += 1
                print(f"  {src}: {got}/{n}", flush=True)
                if got >= n:
                    break

    accept("abo", [(os.path.basename(k), f"{P.ABO}/{k}") for k in abo_keys], N_ABO)
    accept("coco", [(f, P.COCO_IMG.format(f)) for f in coco_files], N_COCO)
    with open(P.MAN / "owner_forensics_e2fresh.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "source", "name", "file", "w", "h"])
        w.writeheader()
        w.writerows(rows)
    by = {}
    for r in rows:
        by[r["source"]] = by.get(r["source"], 0) + 1
    print("e2fresh", len(rows), by)


if __name__ == "__main__":
    main()
