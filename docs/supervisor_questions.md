# Answers to the supervisor's questions (meeting 1)

Measured 2026-10-20 with the existing `checkpoints/hidden_v2_best.pt` (no retraining).
App setting = strength 0.7 + flat-area mask 0.3 (what TraceMark uses).

---

## Question 1 — Do e-commerce images differ from regular images, and is the system built for them?

### 1a. How they differ (measured)

`scripts/analyse_ecommerce_images.py` on three sets. Every pixel measure is computed at 1024 px.
- **Own:** 47 own product photos (iPhone, one session).
- **ABO:** 60 Amazon listing photos from Amazon Berkeley Objects.
- **COCO:** 60 regular photos from COCO test2017, the same kind of photos HiDDeN was trained on.

| Median (n) | Own (47) | ABO (60) | COCO (60) | What it means for a watermark |
|---|---|---|---|---|
| Flat area (no texture) | 66% | 50% | 5% | Nowhere to hide the signal; a change there is the first thing the eye sees |
| Plain background (border colour) | 36% | 48% | 10% | Same |
| **Pure-white pixels (#FFFFFF)** | **0%** | **37%** | 0% | An added signal is **clipped** at 255: it can only darken, so half of it is lost |
| Texture / edge density | 4.4 | 8.4 | 16.8 | Product photos have 2–4× less texture to mask the watermark |
| Colour saturation | 0.09 | 0.11 | 0.31 | Product photos are close to grey/white; a colour tint stands out |
| Resolution | 0.8 MP | 2.9 MP | 0.3 MP | Marketplaces store large images, then serve resized copies |
| Square images | 0% | 40% (mean) | 7% (mean) | Marketplaces crop or pad to square; a third of ABO is tall portrait (0.85 = 1879×2200) |
| JPEG quality | n/a (PNG) | 76 (every file) | 96 | Marketplaces re-encode everything at fixed quality |

Charts: `output/ecommerce_analysis/flat_background_texture.png`, `colour_white_resolution.png`,
`aspect_ratio.png`.

**Conclusion:** product photos are mostly plain background with little texture and little colour. Real
marketplace photos are additionally pure white, square or tall, and re-compressed. Each of these
makes an invisible watermark both more visible and less robust than on regular photos.

### 1b. Does the watermark behave differently on them? (`tests/test_ecommerce_vs_regular.py`)

30 images per set × 12 attacks (360 attacked images per row). 0 false positives on clean originals in every set.

| Set | Setting | PSNR | ΔE mean / flat | Blind read | Full pipeline |
|---|---|---|---|---|---|
| Own products | app 0.7/0.3 | 47.3 dB | 1.24 / 0.86 | 100% | 100% |
| **ABO products** | app 0.7/0.3 | 46.2 dB | 1.18 / 0.62 | **81.7%** | **91.4%** |
| COCO regular | app 0.7/0.3 | 44.4 dB | 1.63 / 0.78 | 95.8% | 98.6% |
| Own products | full 1.0 | 40.0 dB | 3.27 / 3.19 | 100% | — |
| ABO products | full 1.0 | 40.6 dB | 2.40 / 2.36 | 95.8% | — |
| COCO regular | full 1.0 | 40.0 dB | 2.80 / 2.76 | 98.9% | — |

- **Real marketplace photos are the hardest case.** At the app setting, ABO fails most on native screenshot (17/30),
  brightness +20% (18/30; a white background clips at 255), Instagram filter (21/30) and JPEG q30 (22/30).
- Failures rise with flat area (Spearman ρ = 0.51, p = 0.004) and fall with texture (ρ = −0.41,
  p = 0.026). Photos that are at least 40% white failed 24% of blind reads; the others failed 13%.
- **Our own 47 photos overestimate robustness.** Their backdrop is light grey, not pure white, so they never
  hit the clipping problem. Thesis results should report ABO alongside them.
- The flat-area mask does what it should for visibility: on flat areas ΔE is 0.62 (ABO), below the
  "just noticeable" level of ~1.

### 1c. Where the design is already e-commerce-specific

| E-commerce property | Design decision | Checked? |
|---|---|---|
| Seller always keeps the original | Retrieve–Align–Verify uses it to undo crops, rotation, screenshots | Yes: ABO 81.7% → 91.4% |
| Large flat / white backgrounds | Flat-area mask; ΔE (not only PSNR) as the visibility metric | Yes: ΔE flat 0.62–0.86 |
| Marketplace square crop | Aspect-ratio retry in `read_product` (4:3, 3:2, 16:9 and their portraits) | Partly: all 5 ABO misses were tall photos (0.85, 0.52, 0.32) outside that list; alignment recovered 5/5 |
| CDN resizing / thumbnails | `tests/test_in_the_wild.py` (≥ 360 px 12/12, ≤ 128 px lost) | Yes, a known limit |
| Re-encoding at fixed quality | JPEG and WebP in training and in tests | Yes |
| Resellers / leaks | One watermark ID per copy (leak tracing) | Yes: 74/75 |
| Theft scenarios | Attack suite: square crop, CDN, messenger, banners, page screenshot, AI background | Yes |

### 1d. Where it is NOT yet tailored (proposals, not implemented)

1. **The model is trained on COCO, not product photos.** Proposal: train v3 on a mix of COCO and ABO product
   photos, with pure-white backgrounds, so the network learns to hide its signal in the product itself.
2. **Pure-white clipping.** Proposal (no retraining): before embedding, lower pure-white pixels by
   1–2 levels (255 → 253, invisible), so the watermark can push both up and down.
3. **Tall Amazon formats.** Add 6:7 (0.85) and 1:2 to `ASPECT_RATIOS`. Cost: each extra ratio
   adds one blind-read attempt to the false-positive budget.
4. **Brightness on white backgrounds** clips the signal. Proposal: add brightness/levels changes to the
   v3 training distortions.
5. **Evaluation set.** Report ABO (real listings) in the thesis, not only the 47 own photos.

---

## Question 2 — What happens if someone puts another watermark on top of ours?

`tests/test_rewatermark.py`: 40 product photos (20 own + 20 ABO), protected with our watermark at the app
setting, then a second watermark is added. Each case is read clean and after JPEG q70.
- **Baseline:** 39/40 are read blind before anything is added. One busy ABO photo fails, and the full pipeline recovers it.
- **Informed check:** the test also asks whether our exact signal is still there, by comparing against 8 decoy copies that were never issued.

| Second watermark | PSNR vs ours | Our ID, blind (clean / JPEG) | Our ID, full pipeline | Thief's ID read | Informed: ours found |
|---|---|---|---|---|---|
| DCT (Cox) | 41.9 dB | 39 / 39 | 40 / 40 | never | 40/40 |
| LSB | 92.5 dB | 39 / 37 | 40 / 39 | never | 40/40 |
| HiDDeN v1 | 41.1 dB | 39 / 39 | 39 / 39 | never | 40/40 |
| DCT + v1 (+ LSB) stacked | 37.4 dB | 39 / 39 | 39 / 39 | never | 40/40 |
| Small visible "© thief-shop" | 31.4 dB | 39 / 37 | 40 / 39 | never | 40/40 |
| Large tiled visible watermark | 25.1 dB | 39 / 36 | 40 / 38 | never | 40/40 |
| **Our system again** (thief re-protects, same strength) | 46.7 dB | **0 / 0** | **0 / 0** | 28–37 of 40 | **40/40** |
| Our system again, full strength | 40.3 dB | 0 / 0 | 0 / 0 | 40/40 | 30–32 of 40 |
| Our system 2–3 more times | 42–43 dB | 0 / 0 | 0 / 0 | 6–37 of 40 | 38–40 of 40 |

Negative control: the non-TraceMark watermarks applied to **un-watermarked** originals never read as one of our IDs (0/40 in every case).

**What this means:**
- **A watermark from another system does not remove ours.** It acts like a small amount of noise, which the BCH
  error correction absorbs. Visible logos and banners leave the hidden signal readable underneath.
- **A second watermark from our own system overwrites ours for the blind decoder.** The thief's v2 encoder
  is conditioned on the image, so it makes the decoder output *its* message. Our signal is still physically present,
  as the informed check finds it in 40/40 cases at the same strength. But at full strength the informed check drops to 30–32 of 40.
- **Fix, now implemented:** `guard.protect()` runs the detection pipeline on every upload *before*
  watermarking (`guard.precheck`). It refuses (HTTP 409, with a clear message) any image that carries one of our copy IDs, that
  matches a registered original, or that carries a valid TraceMark ID not in the catalogue. Tested
  through the API, in a separate data folder, on 11 scenarios:
  - **Refused:** the protected copy; that copy after JPEG, native screenshot, 8° rotation and promo overlay; the leaked clean original; the same seller uploading it again; a foreign valid ID.
  - **Accepted:** unrelated photos.

### Ownership: who is the rightful owner?

This is the "rightful ownership" problem of Craver, Memon, Yeo & Yeung: *Can invisible watermarks
resolve rightful ownerships?* (Proc. SPIE 3022, 1997), extended as *Resolving rightful ownerships with
invisible watermarking techniques* (IEEE J. Selected Areas in Communications 16(4), 1998): a thief adds their own mark and claims the image. In our
system ownership can be proven:

1. **The thief cannot forge our IDs.** Every ID carries a 10-bit HMAC tag made with our secret key. Without the
   key, a forged ID passes the check with probability 2⁻¹⁰, and with BCH the per-image false-positive rate is about 9 × 10⁻⁶.
2. **We hold the earlier, clean original** with a registration timestamp. The thief's "original" is
   our published copy: it matches our original under SIFT/RANSAC, and it still contains our exact embedded
   signal (informed check 40/40 at the same strength). Our clean original contains nothing of theirs.
   This asymmetry is the standard way to resolve the dispute.
3. **The pre-check stops the attack inside TraceMark itself**, because a protected image cannot be registered twice.

**Limits:**
- The informed check is supporting evidence. It compares against 8 decoy copies, not a calibrated threshold.
- It needs the suspect to be aligned with the original.
- It weakens when a thief overwrites at full strength and then re-compresses (30/40).
- An attacker who runs their *own* copy of our model, with a different key, outside our server is not
  stopped by the pre-check. Then only points 1 and 2 apply.

---

# Meeting 2 — v3 preparation, texture-only embedding, overwrite defences

Measured 2026-10-25/26 with the existing `checkpoints/hidden_v2_best.pt` (no retraining;
v3 is trained in Colab separately). App setting = strength 0.7 + flat mask 0.3.
Each result is tagged with the registered objective it serves (1.2.1–1.2.5, 1.4).

## Request 1 — use the e-commerce analysis to improve the model (v3 prep, 1.2.1)

**Training data (A1).**
- v3 trains on COCO plus **2,500 Amazon (ABO) product photos**, half and half per batch.
- The ABO split is made **at product level** using the ABO listings metadata: any product with an
  image in the evaluation set is excluded from training together with all its other views.
  Result: **0 shared images and 0 shared products**. (The 60 evaluation images belong to 90 products, because variants share photos.)
- No single category may exceed 10% of the training set (ABO is about 30% phone cases): 274 categories.
- The exact images are listed in `data_manifests/abo_train.csv`, `abo_eval.csv` and `coco_eval.csv`, so
  the split is fixed and can be audited. COCO evaluation images are from test2017; training uses val2017.

**New training distortions (A2).**
- `levels`: brightness, black point, white point, so a white background clips at 255. This was the weakest attack on ABO.
- **Overwrite augmentation:** in 15% of steps someone re-protects the image with the same model and a
  random message, and the decoder must still return the *first* message.

**Embedding-side fixes (A3).**
- *White headroom* (255 → 253 before embedding). With v2 at the app setting it raised ABO blind
  reads from 81.9% to 87.8% (full pipeline 91.4% → 94.2%), but the 2-level shift of the
  background itself raises background ΔE from 0.62 to 0.93. v3 embeds nothing on pure white,
  so headroom is redundant there and is **not** used in the v3 run.
- *Aspect ratios 6:7 and 1:2* added to the blind read's square-crop retry:
  - Gain: square-crop reads on ABO 51/60 → 53/60.
  - Cost: 0/1,667 false positives on clean images with either list (95% upper bound 0.18%). The theoretical
    worst case per image rises from 6.0 × 10⁻⁵ to 7.7 × 10⁻⁵ (+29%).
  - Remaining misses: very wide banners (2.8–3.7:1) and photos where the watermark is weak anyway.

**Notebook (A5).** `RUN='v3'` uses colour charge 8, the NVF texture mask (floor 0.1, nothing on pure white,
energy moved into texture), the levels distortion, overwrite augmentation and the COCO+ABO mix.
Data is cached in Google Drive, with a checkpoint every 2,000 steps and resume. Step-by-step guide:
[docs/colab_v3.md](colab_v3.md). Estimated time: about 5.5–6 h on a free T4.

## Request 2 — embed only where there is texture (1.2.2, 1.2.3, 1.4)

Implemented two masks: the existing local-variance mask ("flat"), and the **noise visibility function** (NVF,
Voloshynovskiy et al. 1999): NVF = 1 / (1 + θσ²), θ = D/σ²max. The amplitude is `floor` on flat areas and
full in texture. Optionally nothing at all on pure white, and optionally the removed energy is moved into texture.

`tests/test_texture_masks.py`, existing v2 model (mask applied at embedding only), strength 0.7,
30 own + 30 ABO photos × 12 attacks:

| Mask | ABO PSNR | ABO ΔE / ΔE on background | ABO blind / full pipeline | Own blind / full |
|---|---|---|---|---|
| none | 43.7 | 1.70 / 1.67 | 93.9% / 97.2% | 100% / 100% |
| flat 0.3 (current app) | 46.3 | 1.17 / 0.62 | 81.9% / 91.4% | 100% / 100% |
| flat 0.1 | 46.9 | 1.00 / 0.26 | 71.1% / 85.8% | 95.8% / 99.7% |
| flat 0.0 | 47.1 | 0.95 / 0.15 | 67.5% / 82.5% | 79.2% / 97.2% |
| NVF 0.3 | 47.7 | 0.97 / 0.47 | 75.3% / 88.1% | 98.6% / 100% |
| NVF 0.1 | 49.0 | 0.74 / 0.07 | 53.9% / 69.7% | 37.8% / 74.4% |
| NVF 0.0 (texture only) | 49.3 | 0.68 / 0.005 | 44.2% / 63.1% | 10.6% / 39.7% |
| NVF 0.0 + nothing on white | 49.9 | 0.63 / 0.002 | 42.2% / 61.1% | 11.1% / 39.4% |
| **NVF 0.1 + energy into texture** | 43.4 | 1.35 / **0.29** | **82.8% / 92.8%** | 100% / 100% |
| flat 0.3 + white headroom | 42.9 | 1.37 / 0.93 | 87.8% / 94.2% | 100% / 100% |

- **Texture-only embedding does remove the watermark from the background:** ΔE on flat areas drops to about 0.005.
- **With a model not trained for the mask, robustness collapses:** 63% on ABO, 40% on own photos. Own
  photos suffer more because smooth phones and boxes have almost no texture.
- **NVF 0.1 with energy moved into texture keeps today's robustness** (92.8% vs 91.4%) while halving the
  background change (ΔE 0.29 vs 0.62). The price is more change in textured areas (PSNR 43.4).
  This is the setting v3 is trained with, so the network can learn to work inside the mask.
- **Which photos fail** at the current setting: all 9 failing photos are ABO. The worst three are **small products on a
  large pure-white background** (8–31% product, 68–91% pure white): 4–7 of 12 attacks traced. Own photos never fail.

## Request 3 — defences against overwriting, beyond the upload pre-check (1.2.3, 1.2.5)

**B1. Second, secret-keyed layer in luminance** (`src/dct_layer.py`).
- How it works: Cox spread spectrum on the 1,000 largest DCT coefficients of brightness, with a carrier made from HMAC(server key, copy ID). It is added equally to R, G and B, so v2's colour channel is untouched.
- Test: `tests/test_overwrite_defences.py`, 20 own + 20 ABO photos.

| | PSNR | SSIM | ΔE / background | v2 read, ABO (blind / full) |
|---|---|---|---|---|
| v2 only | 46.97 | 0.9978 | 1.15 / 0.75 | 188 / 215 of 240 |
| v2, then DCT layer | 44.40 | 0.9953 | 1.20 / 0.78 | 183 / 213 of 240 |
| DCT layer, then v2 | 44.35 | 0.9952 | 1.25 / 0.87 | 196 / 218 of 240 |

The layer costs about 2.6 dB PSNR, but almost no visible change (ΔE +0.05). It doesn't hurt v2; own photos stay at 240/240.

When a thief re-protects our published image with v2 (40 photos, v2 + DCT layer):

| Thief | Our v2 read blind | Calibrated colour check | DCT layer | Ownership proven |
|---|---|---|---|---|
| v2 same strength | 0/40 | 32–34/40 | 38–39/40 | **39–40/40** |
| v2 full strength | 0/40 | 0/40 | 34–37/40 | **34–37/40** (v2 alone: 0/40) |
| v2 twice | 0/40 | 4–5/40 | 36–38/40 | **36–38/40** (v2 alone: 5/40) |

(clean and after JPEG q70)

- **Weakness:** the DCT layer is lost under crop 10% (0/40), print-and-photograph (0/40), native screenshot
  (0/40) and the Instagram filter (2–3/40). It is partly lost under brightness +20% (about 50%) and square crop (about 60%).
  Full-image DCT detection is very sensitive to small misalignment and non-linear tone curves.
- **The layers complement each other:** v2 with alignment covers geometry and tone, the DCT layer covers overwriting.
- **Order:** "v2, then DCT" gives the DCT layer larger margins (median similarity 29 vs 19 on clean copies). "DCT, then v2" keeps
  v2 slightly stronger on ABO.
- **In the app:** opt-in with `TRACEMARK_DCT_LAYER=1`. When a scan returns "same picture, watermark unreadable", the
  ownership check runs and the evidence report shows it. Tested: a copy overwritten by a full-strength v2 mark returned
  "same picture", with ownership **present** (DCT similarity 11.1, v2 informed z 2.0).

**B2. Calibrated informed detection.**
- The 8-decoy comparison is replaced by a null distribution of **500 never-issued copies** per photo, giving a z-score
  and empirical p-value. Rule: z ≥ 4.
- **False positives:** 0/240 on images without the tested copy (clean original, a sibling copy with
  another ID, a thief-only image; clean and JPEG). The highest null z was 3.07. The DCT layer had 0/480, highest
  similarity 2.8 against a threshold of 6.
- Re-running `test_rewatermark.py` with the calibrated check is stricter than the 8-decoy version:

| Second watermark on top of ours | 8 decoys (meeting 1) | Calibrated (z ≥ 4) |
|---|---|---|
| Other systems, visible marks, stacked | 40/40 | 40/40 (median z ≈ 7.5) |
| Our v2 again, same strength | 40/40 | 33–34/40 |
| Our v2 again, full strength | 30–32/40 | **0/40** |
| Our v2 two or three more times | 38–40/40 | 0–5/40 |

The earlier "our signal is still underneath" claim holds for marks from other systems and for a same-strength
overwrite. It does **not** hold for a full-strength or repeated overwrite. That is why the DCT layer matters.

**B3. Tamper-evident registration log** (`app/registry_log.py`).
- On every issued copy the log stores the SHA-256 of the original and the copy, the copy, product and seller IDs, and the UTC time. Each record is
  chained to the previous record's hash and signed with an Ed25519 server key. There is an optional RFC 3161 timestamp from an
  external authority (tested with freetsa.org).
- Verification catches a changed record ("contents changed after signing"), a deleted record ("sequence
  gap") and a back-dated record.
- The evidence report shows the record, both file hashes, the signature, the chain and the
  timestamp check. The public key is at `/api/registry/public-key`.
- **Limit:** deleting only the *newest* record can't be seen
  from the chain itself. The external timestamps, or publishing the newest record hash, cover that.

**B4. Copy attack** (Kutter et al. 2000; `tests/test_copy_attack.py`, 40 photos):
the attacker estimates our watermark from a protected copy and adds it to a *different* image, to frame
an innocent seller or fake provenance.

| Residual estimate added to 40 unrelated photos | Our decoder reads the victim's ID | Framed (verdict "watermark") | Flagged "unbound" |
|---|---|---|---|
| exact residual (needs the leaked clean original), ×1 / ×2 | 39/40 / 40/40 | **0/40** | 39/40 / 40/40 |
| median-filter estimate, ×1 / ×2 | 0/40 / 0/40 | 0/40 | 0 |
| high-pass estimate, ×1 / ×2 | 0/40 / 1/40 | 0/40 | 1/40 / 5/40 |

- **The watermark itself can be transplanted** if the attacker has the exact residual: the blind decoder reads it 39–40/40.
  Simple filter estimates don't extract v2's low-frequency colour signal.
- **Defence implemented: content binding** (`DefencePipeline.analyse(verify_content=True)`). After any read,
  blind or aligned, the suspect must show the registered picture of that ID (SIFT/RANSAC plus a gradient structure check,
  ignoring black padding). Transplants become "watermark_unbound": **0 of 240 framed**.
  - The first version checked only blind reads, and 5 of 80 high-pass fakes were framed through the alignment path, because the
    high-pass estimate also carries ghost edges of the victim's photo. Now both paths are checked.
- **Cost:** 1 of 480 genuine attacked copies is flagged (a square crop).
- **Image-bound HMAC tag (the requested design), not implemented.** Binding the tag to a perceptual hash of the
  *registered* original doesn't stop a transplant: the verifier would recompute the tag from the stored hash, and the
  transplanted bits still match. Binding it to the *suspect's* hash breaks genuine reads: a 64-bit pHash
  matched exactly in only 195 of 480 attacked genuine copies (crop 0/40, native screenshot 0/40, square 4/40).
  So 285/480 genuine reads would fail. Content binding gives the same protection without changing the payload.

**B5. Out of scope, worth discussing in the thesis.**
- *Key-conditioned models:* the encoder and decoder take a secret key as an extra input, so each key writes
  and reads its own channel. A thief running the public model with another key could not overwrite our
  channel for *our* decoder, and our decoder could not be fooled by theirs. This needs retraining and key
  management. It is the principled fix for "someone with the same model re-protects the image", which today we
  handle only inside TraceMark (pre-check) and with the second layer.
- *C2PA Content Credentials:* a signed provenance manifest (creator, time, edits) attached to the file, with
  an invisible watermark as a "soft binding" that finds the manifest again after metadata is stripped.
  Marketplaces and camera vendors are adopting it. Our registration log is a server-side version of the
  same idea. Combining the two (a TraceMark ID as the soft binding of a C2PA manifest) would make the evidence
  verifiable by third parties without trusting our server.

## Registered objectives not covered before (1.2.4, 1.4)

**C1. Computational overhead** (`tests/test_overhead.py`):
Apple M1 Pro (10 cores) laptop, median of 5 runs after a warm-up, nothing else running.

| Per image | 512 px CPU | 1024 px CPU | 2048 px CPU | 512 px MPS | 1024 px MPS | 2048 px MPS |
|---|---|---|---|---|---|---|
| Embed (incl. PNG write) | 0.04 s | 0.12 s | 0.52 s | 0.02 s | 0.06 s | 0.21 s |
| Blind read, watermark found | 0.02 s | 0.04 s | 0.07 s | 0.01 s | 0.02 s | 0.07 s |
| Blind read, nothing found (+8 aspect retries) | 0.19 s | 0.22 s | 0.28 s | 0.04 s | 0.06 s | 0.16 s |
| Full pipeline on a rotated copy (20 products) | 0.26 s | 0.46 s | 0.68 s | 0.10 s | 0.30 s | 0.59 s |

| Ownership tools (CPU, 1024 px) | Time |
|---|---|
| DCT layer embed / detect (500 null carriers) | 0.09 s / 0.10 s |
| Calibrated informed check: build (500 decoys) / test | 16 s once per original / 0.01 s |

| Registered products | 10 | 50 | 100 | 250 | 500 | 1,000 |
|---|---|---|---|---|---|---|
| Full pipeline on a rotated copy (CPU) | 0.43 s | 0.57 s | 0.82 s | 1.44 s | 2.89 s | 5.39 s |

Chart: `output/overhead_retrieval.png`.

- **Embedding and blind reading cost well under a second, even at 2048 px on a laptop CPU.** That is negligible next to a
  product upload. The Apple GPU (MPS) is 2–5× faster for the network parts.
- **The bottleneck is retrieval:** SIFT matching against every registered original grows linearly, about 5 ms per
  product (5.4 s at 1,000 products). Registering a product costs about 50 ms. Fine for a shop's catalogue, but a
  marketplace with millions of products needs a global embedding index (DINOv2/CLIP plus approximate nearest neighbours) to
  pick the top-k candidates first. This is still on the roadmap.
- The informed check's 16 s build is a one-off per original and is only needed in a dispute.

**C2. Parameter study on ABO** (`tests/test_parameter_study.py`):
30 ABO photos × 12 attacks per setting. 0/30 false positives on the clean originals (blind and pipeline).

| Mask | Strength | PSNR | SSIM | ΔE / background | Blind | Full pipeline |
|---|---|---|---|---|---|---|
| none | 0.3 | 50.6 | 0.9969 | 0.70 / 0.70 | 66.7% | 80.6% |
| none | 0.5 | 46.5 | 0.9938 | 1.22 / 1.21 | 87.8% | 93.6% |
| none | 0.7 | 43.7 | 0.9907 | 1.70 / 1.68 | 93.6% | 97.5% |
| none | 1.0 | 40.6 | 0.9861 | 2.40 / 2.36 | 95.8% | 98.3% |
| flat 0.3 | 0.3 | 53.3 | 0.9990 | 0.43 / 0.17 | 35.8% | 56.4% |
| flat 0.3 | 0.5 | 49.1 | 0.9977 | 0.82 / 0.40 | 70.0% | 82.5% |
| **flat 0.3** | **0.7 (app)** | 46.3 | 0.9962 | 1.18 / 0.62 | 82.2% | 91.4% |
| flat 0.3 | 1.0 | 43.3 | 0.9937 | 1.69 / 0.94 | 89.2% | 96.7% |
| flat 0.0 | 0.3 | 54.0 | 0.9994 | 0.37 / 0.03 | 22.5% | 37.8% |
| flat 0.0 | 0.5 | 49.9 | 0.9987 | 0.67 / 0.09 | 50.8% | 72.8% |
| flat 0.0 | 0.7 | 47.1 | 0.9979 | 0.95 / 0.16 | 67.5% | 83.1% |
| flat 0.0 | 1.0 | 44.1 | 0.9964 | 1.36 / 0.26 | 77.5% | 90.3% |

Chart: `output/parameter_study_tradeoff.png` (read rate against ΔE and against PSNR).

- **Strength is the main dial:** each step up costs about 3 dB PSNR and gains robustness, with diminishing returns
  above 0.7.
- **At the same overall visibility, masking does not buy robustness.** At ΔE ≈ 1.2, no mask at 0.5 reads 93.6%
  and flat 0.3 at 0.7 reads 91.4%. What masking changes is *where* the change sits: the background ΔE is 0.62
  instead of 1.21, which matters for white product backgrounds.
- **The full pipeline adds 5–20 points over the blind read**, and the most when the watermark is weak.
- **PSNR hides where the change is:** flat 0.0 at 1.0 and no mask at 0.7 differ by only 0.4 dB PSNR (44.1 vs 43.7),
  yet the background change differs six-fold (ΔE 0.26 vs 1.68). Visibility must be judged with ΔE on flat
  areas, as in meeting 1.

---

# v3 results (trained in Colab, evaluated 2026-10-26)

`checkpoints/hidden_v3_best.pt`: step 28,000 of 40,000. Trained on COCO + 2,500 Amazon product photos (50/50),
NVF texture mask (floor 0.1, nothing on pure white, energy moved into texture), colour charge 8, levels
distortion, overwrite augmentation. Used as trained (strength 1.0). v2 is used at the app setting (0.7, flat mask 0.3).
`tests/test_v3_vs_v2.py`: 30 own, 30 ABO (evaluation split, never trained on) and 30 COCO test2017 photos, 23
attacks (12 classic + 11 modern).

**Visibility (request 2: the watermark only where there is texture)**

| Set | v2 PSNR / ΔE / ΔE background | v3 PSNR / ΔE / ΔE background |
|---|---|---|
| Own photos | 47.3 / 1.24 / 0.86 | 41.9 / 1.27 / 0.79 |
| ABO (pure-white backgrounds) | 46.3 / 1.17 / 0.62 | 41.7 / 1.10 / **0.19** |
| COCO | 44.4 / 1.63 / 0.85 | 42.3 / 1.35 / 0.60 |

- On marketplace photos the background change is **3× smaller**: the white background is untouched and the
  signal sits on the product (`output/v2_vs_v3_signal.png`).
- **PSNR is lower** (about 42 dB) because the same energy is concentrated in textured areas. The perceptual colour
  difference over the whole image is the same or lower. PSNR alone would wrongly call v3 worse.
- On own photos the gain is small (0.86 → 0.79). The light-grey wall is not pure white, and its camera noise counts as
  texture for the NVF mask, so v3 still writes there, mostly as brightness speckle.

**Robustness (full Retrieve–Align–Verify pipeline, 23 attacks)**

| Set | v2 blind / full | v3 blind / full |
|---|---|---|
| Own | 72.9% / 95.9% | 72.8% / **99.7%** |
| ABO | 59.0% / 89.4% | 64.1% / **97.7%** |
| COCO | 71.4% / 97.2% | 66.1% / **99.3%** |

(The blind rates include 6 geometric attacks that blind reading cannot handle by design: 0% for both.)

- **Biggest gains** (all 90 photos, full pipeline): 50% off-centre crop 29 → 80, brightness +20% 84 → 90,
  JPEG q30 84 → 90, Instagram filter 84 → 89, CDN WebP 85 → 90, native screenshot 85 → 90.
- **Weaker blind reads:** native screenshot 75 → 39/90, phone photo of a screen 61 → 34/90, print 83 → 77/90.
  Alignment recovers them (90/90 full pipeline). v3's training validation showed the same: perspective,
  screenshot and print were barely decodable without alignment.
- **Mirror:** 86 → 83/90 (full pipeline).
- **False positives:** 0/90 clean originals for both, and 0/2,064 for v3 in `test_hidden_v2_eval.py`
  (own photos: 98% blind across 12 attacks; native screenshot 37/47 blind).
- **Flat synthetic images** (meeting 1 generalisation gap): 13% (v2) → **82%** (v3).

**Overwriting with the same model** (thief re-protects our published copy; 60 own + ABO photos, clean and JPEG):

| Thief | v2: blind ours / thief's ID | v2: ownership (z ≥ 4) | v3: blind ours / thief's ID | v3: ownership (z ≥ 4) |
|---|---|---|---|---|
| same strength | 0 / 30–44 of 60 | 48–50/60 | 9 / 7–9 of 60 | **60/60** (median z 5.8) |
| 1.5× strength | 0 / 60 | 1/60 | 3 / 48–49 of 60 | **51/60** (median z 4.6) |

The overwrite training worked. A same-strength re-protection now usually produces *no valid ID* instead of the
thief's ID, and our signal stays provable in every case. At 1.5× the thief's ID usually wins the blind read, but
ownership is still proven in 51/60 (v2: 1/60). With the DCT layer (meeting 2, B1) on top, coverage would be
higher still.

**Verdict:** v3 meets the supervisor's request (signal on the product, not the background) and is more robust
on real marketplace photos. Its weakness is blind reading of screen captures, which the alignment step covers.
The app uses v3 automatically when `checkpoints/hidden_v3_best.pt` exists. Copies protected earlier with v2 can
only be read with v2.

---

# Making the watermark immune to a second watermark (beyond the upload check)

Supervisor's question: can our watermark survive a second watermark on top, even one made with our own model,
without relying on the upload pre-check?

**No invisible watermark can be fully immune.** Anyone with the same model can paint a stronger mark on top if they
accept damaging the picture. The achievable goal is that an overwrite either **fails** (a different channel), or
**visibly damages the image**, while ownership stays **provable** (informed check, second layer, signed log).

## 1. How much damage does an overwrite need? (`tests/test_overwrite_cost.py`)

A thief re-protects our published copy with the same model and a random ID, at 1–4× the system's strength.
40 photos (20 own + 20 ABO). "Owned" = calibrated informed check z ≥ 4, or the keyed DCT layer detected.
For reference, our own published copy has ΔE 1.12 (v3). Rule of thumb: ΔE > 2 is visible at a glance.

| Thief strength | Thief's damage ΔE (v3) | v2: owned | v3: owned | v3 + DCT layer: owned |
|---|---|---|---|---|
| 1× | 1.69 | 34/40 | **40/40** | **40/40** |
| 1.5× | 2.10 | 1/40 | 34/40 | **37/40** |
| 2× | 2.53 | 0/40 | 13/40 | **26/40** |
| 3× | 3.39 | 0/40 | 3/40 | 6/40 |
| 4× | 4.21 | 0/40 | 2/40 | 5/40 |

Chart: `output/overwrite_cost.png`.

- **With v2**, a thief removes all ownership evidence at ΔE ≈ 2.1, which is barely visible.
- **With v3**, the evidence holds until the thief's version is clearly visible (ΔE > 2). With the DCT layer it is
  still provable in two thirds of the photos at ΔE ≈ 2.5. Erasing it almost completely needs ΔE ≈ 3.4, which is visible damage.
- **Limit:** the DCT layer helps less against a v3 thief (26/40 at 2×) than against a v2 thief (34–37/40 at full
  strength, meeting 2). v3 writes partly in brightness, the same channel as the DCT layer.

## 2. The proper fix: a secret-key model (v4)

Today anyone with our model file writes in the **same channel** as we do, which is why an overwrite with our own
model replaces our ID. v4 makes the network **key-conditioned**:

- the secret key (64 bits, derived from the server secret with HMAC) is an extra input to the encoder and modulates its
  per-bit carrier pattern;
- the decoder is conditioned on the key with FiLM layers (Perez et al. 2018), so it reads only marks written with the
  same key;
- training: random keys per image, plus two extra objectives:
  1. With a **wrong key** the decoder must output nothing (no valid ID, so no false positives).
  2. **Someone overwrites with another key** (30% of steps): our key must still read our ID.
- warm start from v3: the new key layers start at zero, so training begins exactly at v3 and only learns the key part
  (20,000 steps, about 3.5 h on a T4).

Expected effect: a copy of our model without our key (a leaked or open-sourced model, a competitor's deployment)
writes into a different channel and cannot erase our ID. An insider with our key is still stopped by the upload pre-check and the signed
registration log. Code, tests and notebook are ready (`RUN = 'v4'`, docs/colab_v3.md). Results follow after the Colab
run: `tests/test_v4_keys.py` (wrong keys, other-key and same-key overwrite) and
`tests/test_v3_vs_v2.py 30 v4=checkpoints/hidden_v4_best.pt` (quality and robustness against v3).

---

# Meeting 3 — final phase (in progress, started 2026-11-09)

Every percentage now has n and a 95% Wilson interval (`src/stats.py`). Objectives in brackets.

## Part 1 — v4 secret-key model (1.2.3, 1.2.5)

v4 trained in Colab for all 20,000 steps (warm start from v3).
- The step-8,000 file `hidden_v4_best.pt` was saved as "best" only because the best-checkpoint score
  subtracts wrong-key decodability, and that rose during training.
- The final model is `checkpoints/hidden_v4_final.pt` (Drive: `hidden_v2_latest.pt` at step 20,000).
- Colab validation at step 20,000: JPEG 82%, levels 95%, combo 43%, PSNR 41.6 dB, other-key
  overwrite 78%, wrong key 81%.

### Result 1 — the secret key does not work (negative result)

`tests/test_v4_keys.py`, 40 photos (20 own + 20 ABO) x 200 random wrong keys = 8,000 tries:

| Checkpoint | Our key reads ours | Wrong key reads OUR ID (should be ~0%) |
|---|---|---|
| step 8,000, clean | 36/40 | 63.5% [62.5–64.6] (5,083/8,000) |
| step 20,000, clean | 38/40 | **75.4% [74.5–76.3] (6,033/8,000)** |
| step 20,000, JPEG q70 | 38/40 | 71.2% [70.2–72.2] (5,697/8,000) |

The decoder reads our ID with almost any key. The key layer added no separation, and separation got
worse with training (Colab validation 62% → 81%).

Likely reasons:
1. **The key only scales the carrier, never flips it.** The encoder multiplies the per-bit carrier
   by `1 + tanh(W·key)`, a factor in (0, 2) (`src/hidden_v2.py`). Each bit keeps the same polarity
   pattern whatever the key, so a decoder with any key can correlate against it.
2. **The decoder can ignore the key.** It was warm-started from v3, which already decodes without a
   key. The key FiLM layers start at zero, so the easiest solution is to leave them near identity.
3. **The penalty is too weak.** The wrong-key loss (weight 0.5, target p = 0.5) works against the
   main decoding loss. Robustness and key separation compete, and robustness won.

Fix, as future work (needs training, so out of scope now):
- Make the key change the sign of the carrier: a fixed key-seeded ±1 spread-spectrum mask or a
  bit-to-carrier permutation, as in classical keyed spread spectrum (Cox et al. 1997), instead of
  a learned positive scale.
- Train from scratch, or with the unkeyed decoder path frozen out, with a stronger wrong-key weight.

Note: cryptographic separation already exists at the payload level. The HMAC tag and XOR mask use
the server key, so a thief with another server key cannot forge IDs we accept.

### Result 2 — v4 is harder to overwrite anyway

`tests/test_overwrite_cost.py`, 40 photos (20 own + 20 ABO). The thief writes over our published copy;
"ownership" = calibrated informed check z ≥ 4. Full table: `output/thesis/overwrite_cost.md`.

| Thief | Strength (thief's ΔE) | v3 ownership | v4 ownership | Thief's ID read v3 / v4 |
|---|---|---|---|---|
| same model, same key | 1× (1.7–1.8) | 40/40 | 39/40 | 8/40 / 3/40 |
| | 1.5× (2.1–2.2) | 34/40 | **39/40** | 33/40 / 23/40 |
| | 2× (2.5–2.7) | 13/40 | **34/40** | 36/40 / 33/40 |
| | 3× (3.4–3.6) | 3/40 | **27/40** | 39/40 / 35/40 |
| | 4× (4.2–4.4) | 2/40 | **10/40** | 39/40 / 35/40 |
| same model, other key (v4 only) | 1× / 2× / 4× | – | 40 / 37 / 30 of 40 | – / 16 / 35 / 37 of 40 |

- The same holds in `test_v3_vs_v2.py` (60 photos): at 1.5x, ownership is v3 51/60 vs v4 59/60.
- **Why v4 is harder to overwrite even though the key fails:** it was trained with 30% other-key
  overwrites. That teaches the encoder to write a mark that survives a second mark from the same
  network. The key is not what does it.
- Blind, our ID survives an other-key thief at 1x in 26/40 photos (v3 same model: 6/40). But that
  only shows a v4 copy without our key overwrites less.

### Result 3 — normal quality: v4 is slightly less robust

`tests/test_v3_vs_v2.py 30` (90 photos x 23 attacks = 2,070 per model):

| | v3 | v4 final |
|---|---|---|
| ΔE (own / ABO / COCO) | 1.27 / 1.10 / 1.35 | 1.03 / 1.06 / 1.26 (slightly less visible) |
| ΔE background (own / ABO / COCO) | 0.79 / 0.19 / 0.60 | 0.57 / 0.17 / 0.54 |
| PSNR (own / ABO / COCO) | 41.9 / 41.7 / 42.3 | 40.7 / 41.2 / 41.7 |
| Blind, all sets | 67.6% [65.6–69.6] | 68.7% [66.7–70.7] |
| **Full pipeline, all sets** | **98.9% [98.3–99.3]** | **96.3% [95.4–97.1]** |
| Full pipeline, ABO | 97.7% [96.3–98.6] | 92.5% [90.3–94.2] |
| 50% off-centre crop | 80/90 | 63/90 |
| Native screenshot / screen photo (blind) | 39 / 34 of 90 | 66 / 62 of 90 |
| False positives, 90 clean originals | 0/90 | 0/90 |

### Re-watermarking with other systems, incl. TrustMark and WAM

`tests/test_rewatermark.py`, 40 photos, `BASELINES=1`. Our ID blind / informed ownership, clean:

| On top of ours | v3 | v4 final | Thief's own system reads its ID |
|---|---|---|---|
| TrustMark (ΔE 1.1–1.2) | 40/40 / 40/40 | 38/40 / 40/40 | 40/40 |
| WAM (ΔE 2.4–2.5) | 40/40 / 40/40 | 37/40 / 40/40 | 40/40 (34/40 after JPEG) |
| TrustMark then WAM (ΔE 2.5–2.6) | 40/40 / 40/40 | 36/40 / 40/40 | WAM 40/40, TrustMark 39/40 * |
| DCT, LSB, HiDDeN v1, visible marks | 40/40 / 40/40 | 37–39/40 / 40/40 | – |
| our model again, 1.5x | 2/40 / 34/40 | 1/40 / **39/40** | – |
| our model 3 times (stacked) | 2/40 / 24/40 | 1/40 / **37/40** | – |

- Industry watermarks do not remove ours. Both marks coexist, and both are readable.
- So the upload pre-check plus the registration log are what decide priority, not "whose mark reads".
- Controls (the same marks on clean originals): 0/40 false reads for every case, both models.
- (*) The test read the second layer with the wrong ID (0/40). Fixed, and re-read on the saved v3
  images: WAM 40/40 and TrustMark under it 39/40, clean and after JPEG q70. The v4 images were
  overwritten before the fix; their main columns are unaffected.

### Decision: the app stays on v3

Criteria: at least as robust, not more visible, 0 false positives, better against overwriting.

| Criterion | v4 final vs v3 | Met? |
|---|---|---|
| At least as robust | 96.3% vs 98.9% full pipeline (CIs don't overlap); ABO 92.5 vs 97.7; 50% crop 63 vs 80 | **no** |
| Not more visible | ΔE equal or lower on every set | yes |
| 0 false positives | 0/90 | yes |
| Better against overwriting | ownership at 2x 34 vs 13/40, at 3x 27 vs 3/40 | yes |
| (key works) | wrong key reads our ID 75% | no |

- **The app stays on v3.** `app/guard.py` no longer auto-loads any v4 file;
  `TRACEMARK_CHECKPOINT=checkpoints/hidden_v4_final.pt` still tries it.
- **For the thesis:** v4 shows that training with overwrite augmentation buys overwrite resistance,
  at a cost of ~2.6 pp normal robustness (5 pp on marketplace photos). Key conditioning by
  positive carrier scaling does not create key separation.

## Part 2 — overwriting

### 2.1 New verdict `watermark_overwritten` (ownership dispute)

When a scan finds the registered picture but no readable ID, the app tests every issued copy of that
product with the calibrated informed check (z against 500 never-issued copies, threshold 4), plus the
DCT layer if present. If one of our copies is found, the verdict is `watermark_overwritten`.

The scan result and the evidence report show:
- the copy;
- z and the empirical p;
- the ID the blind decoder read instead (if any);
- the signed registration record with its time.

**Bug fixed on the way:** the app's ownership check rebuilt the reference with v2's settings
(strength 0.7, flat mask 0.3), although the app embeds with v3 at 1.0 and its own mask.

`tests/test_overwritten_verdict.py`: v3 as deployed, 40 photos (20 own + 20 ABO), two issued copies per
product (A published, B never published):

| Scenario | Should fire | Result (clean = JPEG q70) |
|---|---|---|
| thief re-protects copy A, same strength | yes | overwritten → A: 29/40 [57–84%]; ours still read directly: 11/40; **our copy identified 40/40** |
| thief re-protects copy A, 1.5× | yes | overwritten → A: 31/40 [62–88%]; read directly: 2/40; same picture only: 7/40 |
| clean original; original + thief's own mark; + Cox DCT; + LSB; + visible logo; rotate 8°; off-centre crop; page screenshot | no | **0/520 [0–0.73%]** overwritten; 1,034 informed tests, highest z 2.81 |

- **The wrong copy (B) was never named.**
- **A thief who watermarks a leaked *clean* original doesn't trigger the verdict** (0/80). This is
  correct: our copy's signal isn't in that image.
- Through the API (separate data folder, port 8765) the verdict, the evidence panel and the report
  all worked. Copy #4097 was overwritten with v3 and an unregistered ID. Result: overwritten,
  thief's ID 900000, z 4.9, record #1 verified. The other copy scored z 1.8.
- **Cost:** each dispute scan builds the 500-decoy null once per issued copy, about 15 s per copy
  on CPU. A product with 2 copies takes about 30 s per scan. It only runs when the result would
  otherwise be "same picture".

### 2.2 Overwrite-resistance table

Done: `output/thesis/overwrite_cost.md` (from `output/overwrite_cost_summary_v3_v4final.csv`).
- Models v3 and v4 final.
- Thieves: same model (same key), other key, TrustMark and WAM, each at 1–4x.
- Columns: thief's ΔE, ΔE background, PSNR, our ID read blind, ownership proven, thief's ID read.

Results: Part 1, Result 2.
- TrustMark and WAM on top never prevent ownership (v3 40/40 at every strength; WAM 4x 38/40, ΔE 7.5).
- v2 and v3+DCT rows are from the earlier run (Meeting 2 / CLAUDE.md) and were not re-run.

### 2.3 Spatial redundancy — design note

`docs/spatial_redundancy.md`: tiles with per-tile keys. Expected trade-offs:
- **Better:** large crops, and overwriting gets more expensive.
- **Worse:** per-tile robustness, small thumbnails, and up to K× blind false positives.
- **Risk:** seams at tile borders.

It also describes a 1-day experiment without training.

## Part 3 — real-world capture dataset (1.2.3, 1.4)

Prepared:
- `docs/real_world_protocol.md`: checklist.
- `data/real_world/to_capture/`: 20 v3 copies + 10 controls (+ 20 v4 copies with `--add v4`),
  viewer, listing pages, shop page, key page.
- `scripts/sort_captures.py`: files captures by picture match, not by watermark.
- `tests/test_real_world.py`: evaluation.

Smoke test with 6 real headless-Chrome page captures:
- 3/4 protected traced (all via alignment), 0/3 false positives.
- **Finding:** an ABO fabric swatch (repetitive texture) gives SIFT 0 matching points, so neither
  the sorter nor retrieval can place it. This is a retrieval limit to report.

## Part 4 — comparison with pretrained watermarks (1.2.4, 1.4)

`tests/test_baselines.py 30`: 90 photos (30 own + 30 ABO + 30 COCO) x 23 attacks = 2,070
attacked images per system and setting. Tables: `output/thesis/baselines.md`. Chart:
`thesis/figures/baselines.png`.

Systems:
- TrustMark (Adobe, model Q, 61 data bits);
- Watermark Anything (WAM, Meta, MIT weights, 32 bits; we count it as detected when the
  predicted mask covers ≥ 50% of the image);
- ours (v3, 30 data bits).

Settings:
- "Matched" = each system's strength tuned by bisection to our ΔE (~1.1–1.2).
- "+RAV" = the same Retrieve–Align–Verify wrapper around every system.
- "Deployed" = our full app pipeline.

| System | Setting | PSNR | ΔE / ΔE bg | False detections, clean | Blind | +RAV |
|---|---|---|---|---|---|---|
| ours v3 | default | 42.0 | 1.24 / 0.53 | 0/90 | 67.6% [65.6–69.6] | 97.5% [96.8–98.1]; deployed 98.9% [98.3–99.3] |
| TrustMark | default | 43.9 | 0.41 / 0.31 | **2/90** | 72.0% [70.1–73.9] | 87.0% [85.4–88.3] |
| TrustMark | matched (3.1x) | 34.6 | 1.12 / 0.77 | 2/90 | 70.8% [68.8–72.7] | 85.9% [84.4–87.4] |
| WAM | default | 40.2 | 2.53 / 1.60 | 0/90 | 79.9% [78.1–81.5] | 91.0% [89.7–92.2] |
| WAM | matched (0.86x) | 47.2 | 1.09 / 0.68 | 0/90 | 46.3% [44.2–48.5] | 66.6% [64.6–68.6] |

Write-up notes:
- **Our blind decoder is not the best.** Blind, ours (67.6%) is below TrustMark (72.0%) and WAM
  (79.9%).
  - WAM's lead comes at twice our ΔE (2.53; background 1.60, i.e. visible). At our ΔE, WAM falls
    to 46.3%.
  - TrustMark is the least visible (ΔE 0.41).
  - Turning TrustMark up 3x to our ΔE does not make it more robust (70.8%).
- **The pipeline is the main contribution, and it is system-independent.** RAV adds +29.9 pp to
  ours, +15.0 to TrustMark and +11.1 to WAM. With RAV, ours is highest at equal or lower
  visibility.
- **Where the baselines win:**
  - TrustMark reads blind:
    - native screenshot: 90/90 (ours 39/90);
    - screen photo: 69/90 (ours 34);
    - print-photo: 90/90 (ours 77).
  - TrustMark and WAM read mirrored images blind (89–90/90). Ours reads 0 blind and 83/90 even
    with RAV.
  - WAM reads off-centre crops blind (70%: 90/90, 50%: 58/90; ours 0 blind).
  - WAM reads perspective blind: 80/90.
- **Where ours wins:**
  - inpaint 89/90 (TrustMark 63);
  - brightness 89 (TrustMark 76, WAM 82);
  - Instagram filter 88 (70 / 79);
  - CDN WebP 360 px 87 (72 / 33);
  - JPEG q30 89 (WAM 45).
  - TrustMark stays at 14/90 on the 70% off-centre crop and 0/90 on the 50% crop even after
    alignment. Ours: 85 and 63.
- **False positives:** TrustMark detected a watermark in 2/90 clean originals [1–8%]. Ours and WAM:
  0/90 [0–4%]. n = 90 is small; our own false-positive evidence is 0/500 (ablation) and 0/2,064
  (test_hidden_v2_eval).
- **Speed:** all comparable at 1024 px. Embed 0.16 / 0.19 / 0.28 s, read 0.04 / 0.06 / 0.17 s
  (ours / TrustMark / WAM, M1 CPU).
- **Fairness caveats:**
  - Payloads differ (30 vs 61 vs 32 bits).
  - The baselines are general-purpose, while ours was trained on product photos (the evaluation
    split is never used in training).
  - The WAM detection rule is ours.
  - "Matched" means matched whole-image ΔE, not matched background ΔE.

## Part 5 — ablation, statistics, reproduction (1.4)

`tests/test_ablation.py 30 30 500`: v3, 60 photos (30 own + 30 ABO) x 23 attacks = 1,380;
false positives on 500 never-protected ABO photos. Table: `output/thesis/ablation.md`.

| Removed | Traced | False positives (n = 500) |
|---|---|---|
| nothing (full system) | 98.7% [97.9–99.2] | 0/500 [0–0.76%] |
| alignment (blind only) | 68.4% [65.9–70.8] | 0/500 |
| aspect-ratio retry (full / blind only) | 98.7% / 64.0% [61.4–66.5] | 0/500 |
| BCH (exact 30 bits; full / blind only) | 80.8% [78.6–82.8] / 55.6% [52.9–58.2] | 1/500 |
| HMAC tag | 98.7% (no robustness gain) | **6/500 = 1.2% [0.55–2.59]** |
| texture mask (same v3 network, no mask) | 95.7% [94.4–96.6]; ABO 97.7 → 91.7% | – |

- Alignment is the largest single contribution (−30 pp).
- BCH next (−18 pp).
- The HMAC tag costs no robustness and is what keeps false positives at 0.
- The aspect-ratio retry matters for blind reads (marketplace_square 59 → 10/60) but alignment
  covers it in the full pipeline.
- Without the mask, whole-image ΔE is lower (0.63 vs 1.18) but background ΔE higher (0.76 vs 0.50).
  The mask moves the change off the white background (same finding as the parameter study).
  Part of the robustness drop is a train/test mismatch: v3 was trained with the mask.
- HiDDeN v1 residual vs legacy embedding: PSNR 41.6 vs 25.0 dB (n = 10).
- Every percentage in `output/thesis/*.md` has a 95% Wilson interval (`src/stats.py`).
- `bash scripts/reproduce_all.sh` rebuilds all tables and figures.

## Follow-up — mirror fix and 1,000-image false-positive check (1.2.3, 1.4)

`tests/test_mirror_fp.py 30 1000` (v3): 90 protected photos (30 own + 30 ABO + 30 COCO). Negatives:
1,167 never-protected images = 1,000 ABO negatives + the 90 clean originals of registered products +
77 other own/ABO/COCO photos.

`read_product(try_mirror=True)` reads the horizontally flipped image when every other attempt fails.
It is off by default in the library, so earlier results are reproducible. **On in the app**
(`app/guard.py`).

| Mirrored copy | Blind | Blind + mirror retry | Full pipeline | Full + mirror retry |
|---|---|---|---|---|
| mirror | 0/90 [0–4.1%] | **90/90** [95.9–100%] | 83/90 | **90/90** |
| mirror + JPEG q70 | 0/90 | 90/90 | 85/90 | 90/90 |
| mirror + resize 0.5 | 0/90 | 90/90 | 85/90 | 90/90 |

Wrong copy: 0 in every case.

False positives on the 1,167 never-protected images:

| | Without mirror retry | With mirror retry |
|---|---|---|
| Blind decoder returns any ID | 1/1,167 = 0.09% [0.02–0.48] | 1/1,167 (the same image) |
| Pipeline claims a watermark | **0/1,167 [0–0.33%]** | **0/1,167** |

- **The one blind false read is a genuine chance hit**, not a protected image: ABO `4ad940c7.jpg`,
  768x768.
  - Nothing on the direct read. On the 16:9 aspect-ratio retry, BCH corrected 6 errors (its limit
    t = 6) and the 10-bit HMAC tag matched by chance → ID 44,251.
  - That ID is not registered, so the pipeline returned `none`.
- **Expected:** about 8.6e-6 per attempt x 9 attempts ≈ 7.7e-5 per image, so 1,167 images give
  0.09 expected hits. Seeing one has a ~9% chance.
  - Pooled with earlier runs, this is the first chance hit (0/2,064 test_hidden_v2_eval, 0/1,667
    aspect-ratio test, 0/500 ablation).
  - The empirical rate is consistent with theory.
- **It matters at scale only if the random ID is registered.** With R of 2^20 IDs issued, a blind
  chance hit names a registered copy with probability ~R / 2^20.
- **Mitigations (proposed, not implemented):**
  - Accept retry reads (aspect or mirror) only with ≤ 4 corrected errors: ~400x fewer chance hits
    per retry, at a cost still to be measured.
  - Or require alignment confirmation for retry hits.
- The mirror retry doubles the attempts in theory (7.7e-5 → 1.5e-4 per image) but added no false
  reads in 1,167 images.

## Follow-up 2 — industry comparison and overwrite defences without training (2026-11-17)

All tables with Wilson intervals: `output/thesis/baselines.md`, `output/thesis/overwrite_defences.md`.
Logs: `output/logs/followup/`.

### A1 — self-overwrite: each system re-protected by itself (`tests/test_self_overwrite.py 20 20`)

40 photos (20 own + 20 ABO). Thief = same system, other message, 1/1.5/2/3x its default strength.
Clean and JPEG q70 agree within 3/40, clean shown.

| System | 1x | 1.5x | 2x | 3x | Thief ΔE 1x → 3x |
|---|---|---|---|---|---|
| ours v3: original blind / thief read / ownership | 6 / 8 / **40** | 2 / 33 / **34** | 1 / 36 / 13 | 1 / 39 / 3 | 1.69 → 3.39 |
| ours v4 final, same key | 4 / 3 / **39** | 1 / 23 / **39** | 1 / 33 / **34** | 0 / 35 / 27 | 1.77 → 3.58 |
| ours v4 final, other key | 26 / 16 / 40 | 20 / 30 / 39 | 16 / 35 / 37 | 12 / 37 / 33 | 1.79 → 3.62 |
| TrustMark Q: original / thief | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 39 | 0.57 → 1.01 |
| WAM: original / thief | 0 / 3 | 0 / 13 | 0 / 25 | 0 / 37 | 2.82 → 6.22 |
| Video Seal: original / thief | 0 / 40 | 0 / 40 | 0 / 40 | 0 / 40 | 0.22 → 0.58 |

(all counts of 40; ownership = blind read or calibrated informed check z ≥ 4)
- **No system keeps its original message readable blind** after a same-system overwrite (TrustMark,
  WAM, Video Seal 0/40 at every strength). Only ours keeps ownership evidence (informed check).
- TrustMark and Video Seal are overwritten at 1x for an invisible cost (ΔE 0.22–0.57).
- WAM at 1x: neither message readable (3/40 thief), i.e. it destroys rather than replaces.

### A2 + A3 — generative-AI attacks and TrustMark-RM (`tests/test_ai_attacks.py`)
- SD 1.5 img2img (empty prompt, no guidance, DDIM 50, 512 px, seed 0), SD VAE regeneration, rembg
  background replacement, TrustMark-RM. ~3 min per photo for all attacks on MPS, so the baselines
  ran on **30 photos** (`PER_SET=10`: 10 own + 10 ABO + 10 COCO); ours also on all 90.
- Same 30 photos, + RAV (ours: + RAV (deployed pipeline / ownership = pipeline or informed z ≥ 4)):

| Attack | ΔE of attack | ours v3 | TrustMark Q | WAM | Video Seal |
|---|---|---|---|---|---|
| SD VAE regeneration | 3.32 | 26 (27 / 30) | 26 | 22 | **29** |
| background replaced | 17.77 | **25** (26 / 26) | 7 | 2 | 21 |
| img2img 0.1 | 4.81 | **16** (16 / 22) | 0 | 0 | 1 |
| img2img 0.2 | 5.44 | **11** (12 / 17) | 0 | 0 | 0 |
| img2img 0.3 | 6.12 | **7** (7 / 8) | 0 | 0 | 0 |
| img2img 0.5 | 8.25 | 0 | 0 | 0 | 0 |
| TrustMark-RM | 1.34 | **30** (30 / 30) | 2 | 30 | 30 |

  (of 30; blind = +RAV within 1 everywhere — alignment adds nothing against AI attacks)
- Ours on 90 photos, + RAV (pipeline / ownership): img2img 0.1 49 (59 / 79), 0.2 31 (37 / 53),
  0.3 17 (17 / 26), 0.5 0 (0 / 0); background 71 (76 / 77); VAE 83 (85 / 90); TrustMark-RM 90 (90 / 90).
- Ownership via the informed check needs the suspect at the original's size or alignment.
- Only ours survives light img2img; nothing survives 0.5. TrustMark-RM removes only TrustMark.

### A4 — Video Seal 1.0 as 4th baseline
- Installs and runs on the Mac (pip `videoseal` 1.0.1 --no-deps, configs from GitHub, `av` stubbed
  during import). 256 bits, no ECC; detected = ≥ 167/256 bits (binomial p ≤ 1e-6). Default
  scaling_w 0.2, embed 0.34 s/image. In `src/baselines.py`, test_baselines, A1–A3, B1, B2.
- `tests/test_baselines.py` (90 photos x 23 = 2,070): **default ΔE 0.22: blind 81.4% [79.7–83.1],
  + RAV 98.3% [97.7–98.8], 0/90 clean FP**; matched ΔE 0.95: 80.9% / 98.1%.
  Ours v3: ΔE 1.24, blind 67.6%, + RAV 97.5%, deployed 98.9%.
- **Video Seal is the best baseline** — better than ours blind and as good with alignment, at ~1/5
  of our ΔE. Weak on 50% off-centre crop (71/90 vs ours 63/90 — still better) and page screenshot
  blind (0/90). Where ours wins: self-overwrite (Video Seal 0/40 original at 1x), img2img (1/30 at 0.1).

### B1 — peel-off (`tests/test_peel_off.py 20 20 1000`, victim ours v3, 40 photos)
- Stage in `DefencePipeline` (`peelers=`): when a decoder (ours, TrustMark, WAM, Video Seal) reads a
  valid foreign message, regenerate that residual at scales 0.5–4, subtract, read ours again (blind:
  registered IDs only; aligned: `_verify` with the extra tests counted); 2 rounds for stacked marks.
  New verdict `watermark_peeled` (+ `peeled`: systems, messages, scale, stage) in app scan + report.
- Ours on ours, our ID (clean; pipeline before → after):

| Thief × | 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| blind before → after | 6 → 14 | 2 → **35** | 1 → **35** | 1 → 26 | 0 → 6 |
| pipeline before → after | 10 → 18 | 2 → **35** | 2 → **37** | 1 → 29 | 1 → 9 |

  JPEG q70: same within 2/40 except 3x 33/40, 4x 15/40 after peeling. Wrong copy 0 everywhere.
- 1x stays low because the thief's ID is itself unreadable at 1x (8/40, v3 resists overwriting), so
  there is nothing to peel — the informed check covers that case (40/40).
- TrustMark / WAM / Video Seal / TrustMark+WAM on top at 1–4x: ours already read 33–40/40 blind
  before peeling, 39–40/40 after; pipeline 40/40.
- Two layers of ours on top: 2 → 5/40 (not solved).
- **False positives: 0/1,167 never-protected images [0–0.33%], 0/320 clean originals carrying only
  a foreign mark.** Foreign decoders say "present" on never-protected images: TrustMark 28/1,167
  (2.4%), ours / WAM / Video Seal 0 — peeling those still gave no claim.

### B2 — order proof (`tests/test_order_proof.py 20 20`, 40 photos, 25 decoys, z ≥ 4)
- `defence.order_proof`: embed the foreign message m on (a) our issued copy and (b) the clean
  original; t = projection of the suspect onto A − B (t ≈ 1: built on our copy, ≈ 0: on the
  original), thief strength fitted; z against 25 never-issued decoy copies. In the app
  (`guard.order_evidence`) for `watermark_peeled` / `watermark_overwritten`, shown in the report.
- **Positive (thief on our copy): 628/640 = 98.1% [96.8–98.9] "ours first".** Misses: ours 1x 74/80,
  WAM 2x 74/80. **Null (thief on a leaked clean original): 0/640 [0–0.6%] "ours first", max z 3.62.**
- Ours 1x: thief's message read only 13–14/40, the proof used the message the thief claims.
- ~8 s per test (25 decoys, 512 px, CPU).

### B4 — retry rule (`tests/test_retry_rule.py 30`, 90 photos x 23 attacks = 2,070, mirror on)
- Retry reads (aspect / mirror) accepted blind only with ≤ 4 corrected errors, otherwise
  "tentative" and accepted only if alignment shows that product (`retry_confirmed`).
- Full pipeline 2053/2070 = 99.2% with and without the rule (**0.00 pp**); blind 71.7 → 71.3%
  (8 reads move to alignment: native screenshot 4, marketplace square 2, print 1, social 1).
- Never-protected 1,167: blind IDs 1 → 0 (the 6-error 16:9 chance hit becomes tentative), pipeline
  claims 0 → 0. **Kept: `retry_max_errors = 4` on in the app** (library default off).

### App check (separate TRACEMARK_DATA, port 8765, one ABO product)
- Our copy + ours on top at 2x → `watermark_peeled` (ours, message 500123, scale 1.5, 4 bit errors),
  order proof t 0.96, z 7.0 → "our copy came first", in the report; 6.1 s.
- TrustMark on top → `watermark` (0.1 s). Ours 2x on the clean original → `fingerprint_only`, no
  claim (16.9 s). Unrelated COCO photo → `none`.
- Fixed: the order proof took the app lock twice and the scan hung (`guard.order_evidence(p=)`).

### B3 — spatial redundancy, 2x2 tiles (`tests/test_tiles.py 30 30 1000`, v3, no training)
- 60 photos (30 own + 30 ABO) x 23 attacks = 1,380 each. Tiles: PSNR 42.5, ΔE 1.07, ΔE bg 0.53;
  whole: 41.8 / 1.18 / 0.50.
- Full pipeline **98.9% [98.2–99.3] tiles vs 98.7% [97.9–99.2] whole**; blind 65.9 vs 68.4%
  (native screenshot blind 5/60 vs 36/60, screen photo 17 vs 27; alignment recovers all).
- Overwrite by a whole-image thief with our model file (our ID, full pipeline, of 60):
  whole copy 17 / 3 / 2 / 1 / 1 at 1/1.5/2/3/4x; **tiled copy 60 / 60 / 60 / 59 / 59**.
  A thief who also tiles (the code is public): 27 / 7 / 4 / 3 / 2 — no lasting gain.
- False positives 0/1,000 tiles, 1/1,000 whole (blind ID, no retry rule).
- **Decision rule failed: 50% off-centre crop 55/60 = 91.7% < 94%** (jpeg_q30, cdn_webp_360 no drop,
  FP 0) → **not adopted**. The overwrite gain only holds against a thief who doesn't know the
  tiling.

### Summary of overwrite defences
`docs/overwrite_defences.md`: pre-check / informed / DCT / v4 / peel-off / order proof / tiles, with
what each stops, thief strength, false positives, cost.

## Follow-up 3 — real-world captures vs simulations (2026-11-24, v3 at strength 1.0)
Data: `data/real_world` (git-ignored), 20 products (10 own + 10 ABO) x one capture per type, 10 clean controls per type; labels by
`scripts/label_by_order.py` (capture order + SIFT check). `tests/test_real_world.py --informed`; tables and comparison:
`output/thesis/real_world.md` (`python scripts/real_world_report.py`). Wilson 95%; simulation = `tests/test_v3_vs_v2.py`, own + ABO, n = 60.
- **Full pipeline 97/99 = 98.0% [92.9–99.4]**, wrong copy 0/99, false positives on controls 0/50 (10 distinct pictures x 5 types; upper bound 7.1%).
- Per type, blind / full: Mac screenshot 100% (`screenshot_100`) 5/20 = 25% [11–47] / 20/20 = 100% [84–100];
  `page_screenshot` 0/20 / 18/20 = 90% [70–97]; iPhone photo of the screen (`phone_photo_front`) 0/19 / 19/19 = 100% [83–100];
  WhatsApp 20/20 / 20/20; Telegram 20/20 / 20/20.
- **Full pipeline matches the simulations in every type** (intervals overlap): native_screenshot 60/60, page_screenshot 58/60 = 96.7%,
  screen_photo 60/60, perspective 60/60, social_recompress / jpeg_q70 60/60.
- **Blind read is lower than simulated on two types:** real screenshot 5/20 vs native_screenshot 36/60 = 60% (intervals just apart:
  upper 46.9 vs lower 47.4) and vs the plain `screenshot` simulation 60/60 (too gentle); phone photo 0/19 vs screen_photo 27/60 = 45%
  (below; equal to `perspective` 0/60). Alignment recovers all of them (15/20 and 19/19 as `watermark_aligned`).
- Messenger round trips (WhatsApp Desktop standard, Telegram compressed) read blind 20/20 each, like the simulations.
- **The 2 misses are both `page_screenshot`, verdict `none`, 0 SIFT inliers:** copy 7005 (own photo: white box on a grey wall, listing 3/30)
  and copy 7012 (ABO: red pen on white, listing 12/30). Low-detail product shown small: no alignment, blind read fails. Labels verified
  against the listing HTML (`listing_03.html` -> `v3_06.png`, `listing_12.html` -> `v3_13.png`). Both were traced in all four other types.
- Limits: one device and one session; the 20 products and 10 controls repeat across types (types are not independent); angled phone
  photos, Instagram and print were not captured.

## Meeting 4 — owner-side forensics against re-watermarking (2026-12-08; `output/thesis/owner_forensics.md`, `docs/research_plan.md` §4b)
- Setup: victim = owner's system (ours v3, TrustMark, WAM, Video Seal), thief = any of the four re-marking the owner's copy (1/1.5/2/3x, clean or
  JPEG 70); positives 150 photos per victim, nulls 1,000 per victim, fresh nulls 1,000 (ours), E3 five issued copies, E4 32 reproduction bundles.
- C1 (restored at thief dE <= 2, >= 90 %): PASS for all four: ours 99.9 %, TrustMark 99.0 %, WAM 97.6 %, Video Seal 100 %.
- C2 (false claims, Wilson upper <= 0.5 %): FAIL as registered. Events: ours 3/1000 + 1/1000 fresh, TrustMark 2, WAM 1, Video Seal 1.
  Six are order-proof events where the thief marked the clean original (t between -0.01 and 0.09); two are informed-check events (z 4.08, 4.26),
  expected 0.64 per victim for 50 decoys (the app uses 500).
- Deviation 11 (t >= 0.25 gate on the order proof, fixed before the WAM / Video Seal nulls): 0 positives lost; fired positives t >= 0.39 (5th pct
  0.6-0.8), null tests z >= 3 t <= 0.13. Gated C2: ours 0/2000 (fresh 0/1000), TrustMark 0/1000 (gate derived on these data), WAM and Video Seal 1/1000 each.
- C3 (wrong copy): 0 in all four victims; C5: 32/32 bundles reproduce (same machine); C4: not testable at dE <= 2 (variant-mean dE >= 2.75; A4 at
  scale cut, deviation 12); pilot cases at dE <= 2: thief wins ours 0/72, TrustMark 11/100, WAM 4/39, Video Seal 12/106 (descriptive).
- Open: informed-check events (needs 500 decoys, not run at scale); A1/A2 at scale not run (pilot results stand); A3/A5/A6 not run.

