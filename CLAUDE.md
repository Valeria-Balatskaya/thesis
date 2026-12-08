# Project context for Claude

Bachelor's thesis: **steganography and digital watermarking to protect product
images in e-commerce** — trace a stolen image (screenshots, re-uploads, filters,
AI edits) back to the seller/product it came from. The author develops on a Mac
(Apple Silicon) and previously on Windows; HiDDeN training happens in Google Colab.

## Codebase map
- `src/lsb.py` — LSB baseline (fails every attack; used as negative result)
- `src/dct_watermark.py` — Cox et al. 1997 DCT spread-spectrum. **Non-blind**:
  detection needs the reference image + exact coefficient indices, so it breaks
  under crop/perspective/aspect changes. Very low false-positive rate (0/300).
- `src/hidden_watermark.py`, `src/training/train.py` — HiDDeN v1 (48-bit, 128px) + training loop
- `src/hidden_v2.py`, `src/training/train_v2.py` — HiDDeN v2: residual-style training,
  fixed PSNR budget (residual rescaled to target, no image loss), differentiable
  distortions (real JPEG, perspective, colour, crop, rescale, screenshot, print-photo),
  63-bit payload. Train in Colab with `notebooks/train_hidden_v2.ipynb` (RUN='v3', guide in
  `docs/colab_v3.md`). v3 options, all default off so v2 is bit-identical: `mask_type` flat|nvf
  (noise visibility function), `mask_floor`, `zero_white`, `mask_renorm`, `headroom`,
  distortion set v3 (+levels), `overwrite_prob`; train_v2 takes several `--data` folders with
  `--data-weights`, validates per source, saves every `--save-every` steps
- `data_manifests/` — product-level ABO train/eval split (0 shared images/products), from
  `scripts/fetch_reference_images.py manifest`; `... train` downloads it (Colab)
- `src/bch.py`, `src/payload.py` — BCH(63,30,t=6); payload = 20-bit product ID +
  10-bit HMAC tag, XOR mask. Blind detection, theoretical FPR 8.6e-6 per image
- `src/hidden_v2_inference.py` — `embed_product` / `read_product` (blind, no original needed)
- `src/hidden_inference.py` — embed/decode. `mode="residual"` (default) adds only
  the upsampled watermark residual (~40 dB); `mode="legacy"` = old behaviour (~20-29 dB)
- `src/ensemble.py` — v4 **layered**: HiDDeN residual then DCT in ONE published file.
  `embed_dual_storage` = legacy v3 (two files, HiDDeN copy never published)
- `src/attacks.py`, `src/ecommerce_attacks.py` — attack suites (incl. screenshot,
  print-photograph, native screenshot simulations)
- `src/defence.py` — **Retrieve-Align-Verify** pipeline (`DefencePipeline.analyse`):
  1 blind read -> 2 SIFT+RANSAC retrieval against registered originals (also mirrored)
  -> 3 warp suspect into the original's frame (uncovered pixels filled from the
  UN-watermarked original) -> 4 read again; with one candidate product the bits may
  also be matched to its known codewords (<= ~11 errors at FPR 1e-6 instead of BCH's 6).
  Verdicts: `watermark`, `watermark_aligned`, `fingerprint_only`, `none`, `watermark_peeled`.
  `DefencePipeline(model, peelers=)` = peel-off: a foreign mark read by a peeler (`OursPeeler`,
  TrustMark, WAM, Video Seal) is regenerated, subtracted (scales `PEEL_SCALES`, 2 rounds) and ours
  read again; `order_proof()` = which came first (thief's mark on our copy vs on the clean original,
  z vs decoys, `ORDER_Z` 4). A retry read over `HiddenV2Model.retry_max_errors` is "tentative" and
  accepted only if alignment confirms the product (`retry_confirmed`)
  `informed_score()` = non-blind check for one copy's exact residual (legacy, 8 decoys);
  `InformedChecker` = calibrated version (z vs 500 never-issued copies, `Z_THRESHOLD` 4);
  `ownership_check()` = informed v2 + DCT layer; `analyse(verify_content=True)` = copy-attack
  check (suspect must show the registered picture of the decoded ID -> `watermark_unbound`)
- `src/dct_layer.py` — second, keyed watermark: Cox spread spectrum on 1,000 luminance DCT
  coefficients, carrier = HMAC(key, copy ID), pure luminance delta (v2's colour untouched).
  Informed detection (needs the reference it was embedded on, suspect aligned)
  A product has several *copies*, each with its own watermark ID (leak tracing)
- `src/modern_attacks.py` — off-centre crop, rotate, mirror, perspective, page
  screenshot, phone photo of screen, messenger recompress, promo overlay, inpaint,
  upscale; AI: `regenerate_vae` (SD VAE), `replace_background` (rembg), `img2img` (SD 1.5, DDIM
  50 steps, empty prompt, 512 px, MPS, ~25 s per photo for 4 strengths) — optional,
  `pip install -r requirements-ai.txt`
- `src/stats.py` — Wilson 95% intervals (`pct_ci`, `frac_ci`); every thesis percentage uses them
- `src/attack_suite.py` — the 23-attack thesis suite (same list as test_v3_vs_v2)
- `src/baselines.py` — TrustMark (pip `trustmark`, Q, BCH_5, 61 bits; `remove()` = TrustMark-RM),
  Watermark Anything (third_party/, MIT weights, 32 bits, detected = predicted mask >= 50%) and
  Video Seal 1.0 (pip `videoseal` --no-deps, third_party/videoseal, 256 bits, detected >= 167/256,
  scaling_w 0.2; `av` stubbed during import) behind one interface; each has `foreign_read`/`residual`
  for peel-off;
  `bash scripts/get_baselines.sh`, `requirements-baselines.txt`
- `src/tiles.py` — `TiledModel`: v3 per 2x2 tile, per-tile XOR mask, soft combining (B3, not adopted)
- `app/` — **TraceMark** web app (FastAPI + SQLite, single-page UI in `app/static/index.html`):
  `main.py` routes, `guard.py` service (protect / analyse / attack lab, `STRENGTH = 0.5`;
  `precheck()` refuses uploads that are already watermarked or registered -> HTTP 409;
  `TRACEMARK_DCT_LAYER=1` adds the DCT layer; fingerprint_only scans run the ownership check),
  `registry_log.py` (Ed25519-signed, hash-chained registration log, optional RFC 3161 via
  `TRACEMARK_TSA_URL`; shown on `/report/{id}`; key in `<TRACEMARK_DATA>/keys`),
  `store.py` DB (`app/data/tracemark.db`, git-ignored), `crawler.py` web monitor
  (watchlist crawl + scheduler; `/demo/shop` is a generated thief page to crawl),
  `/report/{id}` printable evidence report. `service.py`, `database.py`, `thesis.db`
  are the legacy v1 app, kept but no longer served
- `tests/` — standalone benchmark scripts (run with `python tests/<file>.py`, not pytest)
- `checkpoints/hidden_final.pt` — trained v1 model, git-ignored, copy manually
  (benchmarks fail with FileNotFoundError without it)
- `checkpoints/hidden_v2_best.pt` — v2 model once trained; evaluate with
  `python tests/test_hidden_v2_eval.py` (real PIL attacks + false-positive regression)

## Key findings so far (tests/test_deployed_benchmark.py, 5 SIPI images x 12 attacks)
| System | Correct seller | PSNR | False positives |
|---|---|---|---|
| v3 dual storage (as actually deployed) | 57% | 41.7 dB | 24/60 |
| v4 layered (current) | 82% | 37.2 dB | 18/60 |

The earlier "91%" (tests/test_ensemble_benchmark.py) attacked both files separately,
which doesn't match what gets published. **All false positives come from HiDDeN**,
and the main cause is the decision rule, not the checkpoint: with 48 bits,
"BER < 0.40" (<= 19 errors) is met by pure random bits with probability 9.7% per
candidate, i.e. ~40% with 5 sellers — exactly the observed 16-24/60. A 48-bit rule
safe at 1e-6 would need BER <= 0.17, which the v1 checkpoint (clean BER 0.19-0.44 in
residual mode) cannot meet. False-positive counts vary a little between runs because
the noise attacks are unseeded.

## Retrieve-Align-Verify results (tests/test_defence_benchmark.py)
35 registered product photos (2 copies each), 12 held out, 17 attacks, 549 attacked images.
| Strength | PSNR | blind only | full pipeline | false watermark claims | wrong copy |
|---|---|---|---|---|---|
| 1.0 | 40.0 dB | 62% | 98% | 0 / 410 | 0 |
| 0.5 (app default) | 45.8 dB | 61% | 96% | 0 / 410 | 0 |

- Blind read fails completely (0%) on off-centre crop, rotation, mirror, perspective and
  page screenshots; alignment recovers 97-100% of them.
- Weak spots at 0.5: 50% off-centre crop (25% of the area) 43% traced (80% at 1.0);
  AI background replacement 92% (n=12); page screenshot 97%.
- AI VAE regeneration: 12/12 read blind at both strengths (n=12 only; full diffusion
  img2img not tested).
- The watermark lives entirely in colour: a luminance-only version of the residual
  reads 0/12. At strength 1.0 a green/purple tint is visible on white backgrounds,
  hence the 0.5 default.
- "Same picture" check: intensity correlation let 31/60 *different photos of the same
  product* through. Gradient correlation at 256px with threshold 0.65 -> 0/60, at the
  cost of a few true matches falling to "none". Sibling photos reach 0.61 at most.
- Leak tracing between two copies of one product: 74/75 correct, 0 confused.
- Run times: ~5-10 min on CPU. Results at 1.0 predate the stricter structure check
  (its robustness columns are unaffected; control B was 31/60 then).

## Visibility (measured 2026-10-05, 12 product photos, CIEDE2000; ~1 = just noticeable)
| Model / setting | PSNR | dE mean | dE on flat areas | notes |
|---|---|---|---|---|
| v2, strength 1.0 | 40.0 | 3.2 | 3.2 | green/purple tint clearly visible on white |
| v2, 0.5 | 45.8 | 1.6 | 1.6 | still visible to the author |
| v2, 0.7 + flat mask 0.3 (app default) | 47.5 | 1.2 | 0.85 | full pipeline 95% (584 imgs), 50% crop 20% |
| v3 trial (chroma_weight 8, mask_floor 0.3) | 45.2 | 0.40 | 0.29 | 20-min local trial on synthetic data |

- v2 carries its signal entirely in low-frequency colour; no strength/mask setting is both
  invisible and robust. PSNR does not capture this — use `src.metrics.visibility` (dE).
- v3 = same network trained with `--chroma-weight 8 --mask-floor 0.3` (colour changes cost
  8x in the budget; 30% amplitude on flat areas). The trial read 12/12 clean, JPEG 30,
  messenger, CDN 360 but 0/12 native screenshot and screen photo — the same geometric
  gap the first v2 trial had before full training. **Needs the full Colab run**
  (`notebooks/train_hidden_v2.ipynb`, RUN='v3'); the app prefers
  `checkpoints/hidden_v3_best.pt` when present. Not yet proven robust.

## In-the-wild checks (tests/test_in_the_wild.py, 12 photos, v2 0.7/0.3)
- Real headless-Chrome captures of a listing page: photo shown at 480px (1x, 2x) 12/12,
  340px on a 3x phone 12/12, 320px 11/12, **200px search-grid 0/12**. All via alignment.
- Simulated CDN re-encodes (WebP/JPEG q80): >= 360px 12/12; 192px 10-12/12; **<= 128px lost**.
- `scripts/field_test.py <folder>` scores images collected by hand (marketplace
  downloads, OS screenshots, phone photos, messenger forwards) against the app's catalogue.
- Allegro: listing images are served by its CDN in fixed sizes; crawling listing pages is
  blocked by bot protection and against the terms — use the official REST API
  (developer.allegro.pl, OAuth) to list offers and their image URLs, then feed those to
  `app/crawler.py`. Not implemented (needs the user's API credentials).

## E-commerce vs regular images (2026-10-20, docs/supervisor_questions.md)
Supervisor Q1. `scripts/fetch_reference_images.py` downloads 60 ABO (Amazon Berkeley Objects,
real listings, CC BY 4.0) + 60 COCO test2017 photos (seed 0) into git-ignored `data/abo_sample`,
`data/coco_sample`. `scripts/analyse_ecommerce_images.py` -> `output/ecommerce_analysis/`.
| median | own 47 | ABO 60 | COCO 60 |
|---|---|---|---|
| flat area | 66% | 50% | 5% |
| pure white #FFFFFF | 0% | 37% | 0% |
| edge density | 4.4 | 8.4 | 16.8 |
| saturation | 0.09 | 0.11 | 0.31 |
| square (mean) / JPEG q | 0% / PNG | 40% / 76 | 7% / 96 |
`tests/test_ecommerce_vs_regular.py` (30/set x 12 attacks, v2, 0 FP everywhere):
| set | app 0.7/0.3 blind / full | dE flat | full 1.0 blind |
|---|---|---|---|
| own | 100% / 100% | 0.86 | 100% |
| ABO | **81.7% / 91.4%** | 0.62 | 95.8% |
| COCO | 95.8% / 98.6% | 0.78 | 98.9% |
- Real marketplace photos are the hardest case; own photos (grey backdrop, no pure white)
  overestimate robustness -> report ABO in the thesis. ABO weak spots at 0.7/0.3: native
  screenshot 17/30, brightness 18/30 (white clips at 255), instagram 21/30, JPEG30 22/30.
  Failures vs flat share Spearman 0.51 (p .004), vs edge density -0.41 (p .026).
- All 5 ABO marketplace_square blind misses were tall photos (aspect 0.85 = 1879x2200, 0.52,
  0.32) not in `ASPECT_RATIOS`; alignment recovered 5/5.
- Proposed, not implemented: train v3 on COCO+ABO incl. pure-white backgrounds; pre-darken
  #FFFFFF by 1-2 levels before embedding (headroom against clipping); add 6:7 and 1:2 aspect
  ratios (costs FP budget); brightness/levels in training.

## Re-watermarking (tests/test_rewatermark.py, 20 own + 20 ABO, v2 at 0.7/0.3)
Supervisor Q2. Baseline 39/40 read blind (one busy ABO photo fails, pipeline recovers it).
- Other systems on top (DCT, LSB, HiDDeN v1, stacked 2-3) and visible marks (small corner,
  large tiled): ours still read blind 36-39/40 (clean/JPEG q70), pipeline 38-40/40, thief ID
  never; control (same marks on un-watermarked originals) 0/40 false positives each.
- **Our own v2 on top overwrites ours for the blind decoder**: ours 0/40; thief's ID read
  28-37/40 (same strength), 40/40 (thief at full strength); 2-3 v2 layers -> mostly nothing.
  Our residual is still present: `defence.informed_score` (correlation of suspect-original with
  our exact residual, large changes clipped) beats all 8 never-issued decoy copies in 40/40
  (same strength), 30-32/40 (thief full strength), 38-40/40 (stacked). Evidence, not a
  calibrated threshold; needs alignment.
- Fix: `guard.precheck()` before protecting. API test in a separate TRACEMARK_DATA folder,
  11 scenarios all correct (copy, +JPEG, +native screenshot, +rotate 8, +promo overlay, leaked
  clean original, same seller again, foreign valid ID -> 409; unrelated photos -> accepted).
- Ownership argument: HMAC key (can't forge our IDs) + we hold the earlier clean original;
  Craver et al. 1997/1998. Not covered: an attacker running their own copy of the model with
  another key outside our server (pre-check doesn't apply there).

## Meeting 2 results (2026-10-25/26, v2 checkpoint only; details in docs/supervisor_questions.md)
- **Texture masks** (`tests/test_texture_masks.py`, 0.7, 30 own + 30 ABO x 12 attacks): ABO
  blind/full: none 93.9/97.2 (dE flat 1.67), flat 0.3 81.9/91.4 (0.62), NVF 0.0 44.2/63.1
  (0.005), **NVF 0.1 + renorm 82.8/92.8 (0.29)**, flat 0.3 + headroom 2 87.8/94.2 (0.93). Own
  photos collapse with texture-only (NVF 0.0 39.7% full) because phones/boxes are smooth.
  Untrained masking kills robustness; v3 trains with NVF 0.1 + zero_white + renorm. All 9
  failing photos at the app setting are ABO; worst = small product on big white (8-31% product).
- **Aspect ratios** 6:7, 1:2 (`tests/test_aspect_ratios.py`): square crop on ABO 51 -> 53/60;
  0/1,667 clean false positives both lists; theoretical 6.0e-5 -> 7.7e-5 per image.
- **DCT layer** (`tests/test_overwrite_defences.py`, 20 own + 20 ABO): -2.6 dB PSNR, dE +0.05,
  v2 robustness unchanged. Thief re-protects with v2: ownership (informed or DCT) 39-40/40 same
  strength, 34-37/40 full strength (v2 alone 0/40), 36-38/40 twice. DCT lost under crop, print,
  native screenshot, instagram (0-3/40), brightness ~50%. False positives: informed 0/240 (max z
  3.07), DCT 0/480 (max sim 2.8).
- **Calibrated informed check** in `test_rewatermark.py`: other systems/visible marks 40/40
  (median z ~7.5); our v2 again same strength 33-34/40, full strength 0/40, 2-3 layers 0-5/40
  (the 8-decoy version had said 40, 30-32, 38-40 - it was too optimistic).
- **Copy attack** (`tests/test_copy_attack.py`, 40 photos): exact residual transplants read
  39-40/40 blind; content binding flags them all, 0/240 framed; cost 1/480 genuine copies.
  pHash-bound tag rejected: pHash exact match only 195/480 attacked genuine copies.
- **Overhead** (`tests/test_overhead.py`, M1 Pro): embed 0.04/0.12/0.52 s CPU at 512/1024/2048
  px (MPS 0.02/0.06/0.21); blind hit 0.02-0.07 s; full pipeline 1,000 products 5.4 s (linear,
  ~5 ms/product) -> needs a global embedding index for marketplace scale.
- **Parameter study** (`tests/test_parameter_study.py`, 30 ABO): strength 0.3-1.0 x mask
  none/flat 0.3/flat 0.0; at equal whole-image dE masking does not add robustness, it moves the
  change off the background. Table/chart in output/parameter_study*.
- Runs in parallel thrash the CPU (two torch processes -> 10-50x slower). Run benchmarks one at
  a time.

## v3 results (2026-10-26, tests/test_v3_vs_v2.py, 30 own + 30 ABO + 30 COCO, 23 attacks)
`checkpoints/hidden_v3_best.pt` (step 28,000; NVF 0.1 + zero_white + renorm, chroma 8, levels,
overwrite 0.15, COCO+ABO). v3 as trained (strength 1.0) vs v2 at 0.7/0.3:
- dE on background: ABO 0.62 -> 0.19, COCO 0.85 -> 0.60, own 0.86 -> 0.79 (grey wall noise counts
  as texture). PSNR ~42 dB (energy concentrated in texture), whole-image dE equal or lower.
- Full pipeline: ABO 89.4 -> 97.7%, own 95.9 -> 99.7%, COCO 97.2 -> 99.3%; 50% off-centre crop
  29 -> 80/90. Blind screen captures weaker (native screenshot 75 -> 39/90, screen photo
  61 -> 34/90), recovered by alignment. 0 false positives (0/90; 0/2,064 in test_hidden_v2_eval,
  own photos 98% blind). Synthetic flat images 13% -> 82%.
- Overwrite with the same model: ownership (informed z >= 4) 60/60 same strength (v2 50/60),
  51/60 at 1.5x (v2 1/60); thief's ID read only 7-9/60 at same strength (v2 30-44/60).
- The app picks v3 automatically; v2-protected copies (Desktop copy's app/data has 4) are not
  readable by v3. ~/thesis/.venv lacks packages: run with the Desktop copy's venv or reinstall.

## Overwrite cost + v4 (2026-10-27)
- `tests/test_overwrite_cost.py` (20 own + 20 ABO, thief = same model at 1-4x): ownership
  (informed z>=4 or DCT) v2 34/40 at 1x, 1/40 at 1.5x (thief dE 2.06); v3 40/34/13/3/2 of 40
  at 1/1.5/2/3/4x (dE 1.69/2.10/2.53/3.39/4.21); v3+DCT 40/37/26/6/5. DCT layer helps less
  against a v3 thief (v3 writes partly in luminance).
- v4 = key-conditioned model (`key_dim` 64): key modulates the encoder carrier + key channels;
  decoder FiLM on deep and fine features; zero-init, warm start from v3 (`--init-from`).
  Training: random keys, wrong-key loss (logits -> 0), other-key overwrite (prob 0.3).
  Deployment key = HMAC(WATERMARK_MODEL_KEY or WATERMARK_KEY, "model-key"). Notebook RUN='v4'
  (20,000 steps); evaluate with tests/test_v4_keys.py and test_v3_vs_v2.py 30 v4=... .
  Trained and evaluated 2026-11-14 (see Final phase): key does not separate; app stays on v3.

## Final phase (2026-11-09, branch feature/final-phase, docs/supervisor_questions.md "Meeting 3")
- `~/thesis/.venv` now has every requirement (+ AI, + baselines): use `.venv/bin/python`.
- v4 tooling ready: `HiddenV2Model` takes `key=` on embed/read and `other_key(seed)`; tests have
  same-key and other-key thieves; `bash scripts/evaluate_v4.sh` runs the whole v4-vs-v3 evaluation.
  App picks the first checkpoint that loads (v3 -> v2; v4 only via TRACEMARK_CHECKPOINT); `TRACEMARK_CHECKPOINT` pins one.
- New verdict `watermark_overwritten` (`defence.mark_overwritten`, app scan + report): fingerprint_only
  + informed z >= 4 (or DCT layer) for one issued copy. tests/test_overwritten_verdict.py (v3, 40
  photos, 2 copies each): our copy identified 40/40 (same-strength thief; 29 as overwritten), 33/40
  at 1.5x; false verdicts 0/520 (1,034 tests, max z 2.81); wrong copy never. ~15 s per issued copy.
  Fixed: app ownership check used v2 embed settings with v3.
- Real-world captures: docs/real_world_protocol.md, scripts/prepare_real_world.py (data/real_world/,
  git-ignored), scripts/sort_captures.py, tests/test_real_world.py. Repetitive textures (ABO fabric
  swatch) give SIFT 0 matches -> retrieval limit.
- tests/test_baselines.py (resumable, output/baselines/), tests/test_ablation.py (output/ablation/),
  scripts/reproduce_all.sh (~13-15 h) + scripts/thesis_tables.py -> output/thesis/*.md, thesis/figures/.
- thesis/: outline.md (objective mapping INFERRED, user must confirm wording), references.bib (36,
  recent ones verified online), uml/*.puml (render: brew install plantuml; scripts/render_uml.sh).
- **v4 evaluated (2026-11-14)**: trained 20,000 steps; final = checkpoints/hidden_v4_final.pt (step 8,000
  = hidden_v4_best.pt). **Key does not work**: wrong keys read our ID 75.4% of 8,000 tries (step 8,000:
  63.5%); cause: key only scales the carrier by (0, 2), never flips its sign. **But more overwrite-
  resistant** (overwrite augmentation): same-key thief ownership 1.5x/2x/3x/4x v4 39/34/27/10 of 40 vs
  v3 34/13/3/2. Normal robustness lower: full 96.3% vs 98.9% (ABO 92.5 vs 97.7), dE equal or lower,
  0/90 FP. **App stays on v3**; guard.py no longer auto-loads v4 (TRACEMARK_CHECKPOINT to try it).
  TrustMark/WAM on top never block ownership (40/40). Outputs: output/v4_eval/, *_v4final.csv,
  overwrite_cost_summary_v3_v4final.csv (EXTERNAL=trustmark,wam), rewatermark BASELINES=1.
- Mirror retry (`read_product(try_mirror=True)`, on in the app, off by default in the library):
  mirrored copies blind 0/90 -> 90/90, full 83 -> 90/90 (tests/test_mirror_fp.py). False positives on
  1,167 never-protected images: pipeline 0/1,167 both ways; blind decoder 1/1,167 (ABO 4ad940c7.jpg,
  16:9 aspect retry, 6 BCH errors, unregistered ID 44251 = chance hit, ~9% likely at 7.7e-5/image).
- Baselines (tests/test_baselines.py 30; 90 photos x 23 attacks = 2,070 each): blind / +RAV / clean FP.
  ours v3 67.6 / 97.5% (deployed 98.9%), dE 1.24, 0/90; TrustMark Q 72.0 / 87.0%, dE 0.41, 2/90;
  WAM 79.9 / 91.0%, dE 2.53 (visible), 0/90; at matched dE ~1.1: TrustMark 70.8 / 85.9, WAM 46.3 / 66.6.
  Our blind decoder is not the best; RAV is the contribution and helps every system. TrustMark wins
  blind on screenshots/screen photos/print, WAM on off-centre crops/perspective, both on mirror.
- Ablation (tests/test_ablation.py, v3, 60 photos x 23 = 1,380, 500 negatives): full 98.7%;
  -alignment 68.4%; -aspect retry 98.7% full / 64.0% blind; -BCH 80.8% (FP 1/500); -HMAC tag
  FP 6/500; -texture mask 95.7% (dE bg 0.50 -> 0.76).

## Follow-up 2 (2026-11-17, docs/overwrite_defences.md, Meeting 3 notes "Follow-up 2")
- Logs `output/logs/followup/`; tables `output/thesis/baselines.md`, `overwrite_defences.md`.
- **A1 self-overwrite** (test_self_overwrite, 40): TrustMark/WAM/Video Seal keep their original 0/40 at
  1-3x; TrustMark, Video Seal replaced at 1x (thief ΔE 0.57/0.22). Ours v3 ownership 40/34/13/3 at
  1/1.5/2/3x, v4 same key 39/39/34/27.
- **A2/A3 AI attacks** (test_ai_attacks, PER_SET=10 -> 30 shared photos; ours also 90): +RAV of 30,
  ours/TM/WAM/VS: VAE 26/26/22/29; background 25/7/2/21; img2img 0.1 16/0/0/1 (ours ownership 22);
  0.2 11/0/0/0 (ours ownership 17); 0.3 7/0/0/0; 0.5 0 for all; VAE ours ownership 30/30; TrustMark-RM 30/2/30/30 (removes only TrustMark).
  SD ~3 min per photo with all attacks; 90 photos per system was ~4 h.
- **A4 Video Seal** (test_baselines SYSTEMS=videoseal, 2,070): blind 81.4% / +RAV 98.3% at ΔE 0.22,
  0/90 FP; matched ΔE 0.95: 80.9 / 98.1%. Best baseline; ours +RAV 97.5%, deployed 98.9% at ΔE 1.24.
  Video Seal loses to ours on self-overwrite and img2img.
- **B1 peel-off** (test_peel_off, 40): ours-on-ours our ID blind before -> after 1x 6->14, 1.5x 2->35,
  2x 1->35, 3x 1->26 (JPEG 32), 4x 0->6; foreign industry marks never hid ours (39-40/40); stacked
  ours x2 2->5. FP 0/1,167 never-protected, 0/320 originals with only a foreign mark. In the app.
- **B2 order proof** (test_order_proof, 40, 25 decoys): positives 628/640 = 98.1% [96.8-98.9]; thief on
  a leaked clean original 0/640 "ours first" (max z 3.62). ~8 s/test. In app scan + report.
- **B3 tiles** (test_tiles, 60 x 23 + overwrite + 1,000 neg): full 98.9 vs 98.7%, FP 0/1,000; whole-image
  thief can't overwrite tiles (59-60/60 at 1-4x vs 17->1/60) but a tiled thief can (27/7/4/3/2 of 60);
  50% crop 55/60 < 94% and blind native screenshot 36->5 -> **not adopted**.
- **B4 retry rule** (test_retry_rule, 2,070 + 1,167): full pipeline 0.00 pp loss, blind false IDs 1 -> 0
  -> `retry_max_errors = 4` **on in the app** (library default None).

## Real-world captures (2026-11-24, output/thesis/real_world.md, `scripts/real_world_report.py`)
- `data/real_world` labelled with `scripts/label_by_order.py`; v3 at 1.0, 99 captures (20 products x screenshot_100, page_screenshot,
  phone_photo_front (19), WhatsApp, Telegram) + 50 control scans: full pipeline 97/99 = 98.0% [92.9-99.4], wrong copy 0, FP 0/50.
- Full pipeline matches the simulations in every type; blind read is lower on real screenshots (5/20 vs native_screenshot 36/60) and
  phone photos (0/19 vs screen_photo 27/60); the plain `screenshot` simulation was too gentle. Messengers 20/20 blind.
- Misses: 2 `page_screenshot` (copy 7005 white box on grey, 7012 red pen on white), 0 SIFT inliers -> retrieval fallback idea (roadmap D).

## Owner-side forensics against re-watermarking (E1-E4, 2026-11-24 .. 12-08, branch feature/owner-forensics)
Plan, criteria C1-C5 and deviations 1-12: `docs/research_plan.md` (section 4b); tables: `output/thesis/owner_forensics.md`
(`scripts/owner_forensics_report.py`, figure `owner_forensics_tgap.png`); code `src/owner_forensics.py`, `tests/test_owner_*.py`,
`scripts/chain_e2.py` (unattended chain, guarded runner), `scripts/owner_bundle.py` (reproduction bundles).
Victim = owner's system (ours v3, TrustMark, WAM, Video Seal), thief = any of the four re-marking the owner's copy at 1-3x, clean / JPEG 70;
defences = informed check (D=50 decoys, z>=4), peel-off, order proof (t = fitted thief strength; z vs decoys, presence gate).
- **C1 PASS** (restored, thief dE<=2, 150 photos/victim): ours 99.9%, TrustMark 99.0%, WAM 97.6% (54 photos with low-dE cases), Video Seal 100%.
- **C2 FAIL as registered** (needs 0 events at 1,000): ours 3/1000 (+1/1000 fresh photos), TrustMark 2, WAM 1, Video Seal 1. Six of the eight are order-proof
  events where the thief marked the CLEAN original (t ~ 0, z 4.0-5.3, mostly WAM thief); two are informed-check events (WAM, Video Seal victims) = chance
  for D=50 (0.64 expected per 6,000 tests; the app uses 500 decoys).
- **Deviation 11 gate** (order proof also needs t >= 0.25, fixed before the WAM/Video Seal nulls): removes all 6 order events, costs 0 positives
  (fired positives t >= 0.39, null z>=3 tests t <= 0.13). Gated C2: ours 0/2000 incl. fresh test, TrustMark 0/1000 (gate derived on these data),
  WAM 1/1000, Video Seal 1/1000 (informed events, untouched by the gate). Not a fix for the informed-check tail.
- **C3 PASS**: wrong copy 0 in E3 (61-90 photos per victim, 8 h cap). **C5 PASS**: 32 bundles reproduce, max |dz| 0 (same machine).
- **C4 not testable at dE<=2**: variant-mean dE of every pilot estimated-original attack >= 2.75; A4 at scale cut (deviation 12). Pilot cases with
  dE<=2 are descriptive: thief wins ours 0/72, TrustMark 11/100, WAM 4/39, Video Seal 12/106 - an open limit.
- `scripts/reproduce_all.sh` does not include the owner-forensics chain yet; run `scripts/chain_e2.py` (timings in `output/logs/owner_forensics/status.txt`: nulls about 25 h per victim, positives 8-10 h per victim, fresh nulls 20 h).

## Working rules learned the hard way
- The user runs the app on port 8000 with their own data in `app/data/`. Never delete or
  seed it. Test with `TRACEMARK_DATA=<other folder> uvicorn app.main:app --port 8765`.

## Agreed roadmap
1. ✅ Fix architecture (single layered image) + honest benchmark with false positives
2. ✅ HiDDeN v2 trained in Colab, evaluated, and integrated into the app
3. ✅ Geometric alignment (Retrieve-Align-Verify, `src/defence.py`)
4. ✅ Compare with pretrained robust watermarks (TrustMark, Watermark Anything, Video Seal; StegaStamp not done)
5. Partly done: AI attacks (VAE regeneration, background replacement, SD img2img 0.1-0.5). Still open:
   generative inpainting, neural upscaling
6. Partly done: SIFT fingerprint as second layer. Open: global embeddings
   (DINOv2/CLIP) + ANN index so retrieval scales beyond a few hundred products; C2PA
7. Real screenshot / phone-photo / social-platform round-trip dataset (all attacks are
   still simulations)
8. Web monitor discovery: plug a reverse-image-search API (Google Vision Web Detection,
   TinEye) into `app/crawler.py`; today it only crawls a watchlist
9. ✅ Supervisor Q1/Q2: e-commerce image analysis + re-watermarking test + upload pre-check
   (docs/supervisor_questions.md). v3 training should now include ABO product photos
10. ✅ Meeting 2 prep: v3 data/options/notebook, texture masks, DCT layer, calibrated informed
   check, registration log, copy-attack check, overhead + parameter study
11. ✅ v3 trained and evaluated (tests/test_v3_vs_v2.py); app uses it
12. ✅ v4 trained + evaluated: key fails (negative result), better overwrite resistance, app stays v3
13. Final phase (Meeting 3): v4 eval, overwritten verdict ✅, real-world tooling ✅ (captures: user),
   baselines + ablation ✅, reproduce_all ✅, thesis scaffolding ✅
14. **Next:** real-world capture dataset (own screenshots / phone photos / messenger), comparison
   with pretrained watermarks, thesis writing. Later: key-conditioned model, C2PA soft
   binding, global retrieval index

## HiDDeN v2 training notes
- HiDDeN's plain design (spatially constant message map + pooled decoder) stalled at
  ~60% bit accuracy in local trials. What fixed it: a per-bit learnable spatial carrier
  in the encoder (added to the output) plus a shallow full-resolution "matched filter"
  branch in the decoder -> 100% bit accuracy at 40 dB within ~300 steps (no distortions).
- 20-minute local trial (`checkpoints/hidden_v2_trial.pt`: 3,600 steps, batch 16, 405
  synthetic images) on the same 5 SIPI images x 12 real attacks: **55/60 = 92% correct
  product ID, blind, at 40.0 dB, 0 false positives in 1,560 clean images**. Only
  `native_screenshot` fails (0/5). In training validation, strong perspective (10%),
  screenshot and print-photo distortions were still near chance, and crop accuracy
  swung between checkpoints (99% -> 20%), so training was not yet stable.
  These are trial numbers, not thesis results — the Colab run replaces them.
- **Colab model** (`checkpoints/hidden_v2_best.pt`, step 28,000 of 40,000, COCO val2017,
  2.1 it/s on a T4): on the 5 SIPI photos x 12 real attacks **58/60 = 97% correct
  product ID, blind, 40.0 dB, 0 false positives in 1,560 clean images** (v4 layered:
  82%, 37.2 dB, 16/60). Only misses: peppers and splash under `native_screenshot`.
  Colab validation at full severity: perspective 44% decodable, screenshot 69%,
  print-photo 79%, combo 70%, everything else 99-100%.
  **Generalisation gap:** on the 25 procedural pattern images (flat saturated shapes)
  it reads only 13%, even clean (BER ~0.19).
- **Product photos** (`data/products_png/`, 47 iPhone shots of phones/boxes on white or
  grey, 1024x768, git-ignored; convert HEIC with `sips -s format png -Z 1024`):
  `python tests/test_hidden_v2_eval.py checkpoints/hidden_v2_best.pt data/products_png`
  -> **564/564 = 100% across 12 attacks, 0 false positives in 2,064 clean images**.
  Without the aspect-ratio fallback `marketplace_square` was 2/47: the watermark is
  position-dependent, so a centre crop of a 4:3 photo to a square misaligns it.
  `read_product` now pads a failed read back to common aspect ratios (4:3, 3:4, 3:2,
  2:3, 16:9, 9:16) and retries -> 47/47. Limits: only centre crops from those ratios;
  off-centre or arbitrary crops are not handled (roadmap 3). The 47 photos are one
  session, one camera, a handful of products — not independent samples.
- Local trials: `--device mps` with `PYTORCH_ENABLE_MPS_FALLBACK=1` (~3 it/s); CPU is ~10x slower.

## Conventions
- Report numbers honestly, including failures — they go into the thesis discussion.
- Keep legacy code paths so earlier results stay reproducible.
- Don't commit large generated files (`results/`, `output/` are git-ignored).
- Work happens on feature branches merged to main (PR #1, #2 merged; current:
  `feature/v3-results`; PR #3 merged).
