# Research plan: from a strong thesis to a new result

Written 2026-11-24. Goal: turn the project from a well-built system into a result that adds
something new to the field, without new model training, before the thesis deadline (February 2027).

## 1. Where the field stands (literature check, November 2026)

| Work | What it shows | What it leaves open |
|---|---|---|
| Bulychev et al., *Watermarks Attack Watermarks: Re-Watermarking as a Generic Removal Strategy* (arXiv 2605.16796, 2026) | Re-watermarking an already watermarked image removes the original. Tested on 96 dataset × victim × attacker combinations, bit accuracy drops by 25–48%. No gradients, keys or surrogate models needed. | Attack paper only. **No defence proposed.** |
| *Yours or Mine? Overwriting Attacks Against Neural Audio Watermarking* (arXiv 2509.05835, 2025) | Overwriting lets an attacker hijack ownership of audio. | Audio only, no recovery of the original claim. |
| Dong et al., *Residual Transferability in Neural Image Watermarking* (arXiv 2609.32241, 2026) | Forgery: a watermark residual can be copied onto other images. Proposes CoverLock. | Forgery, not overwriting. |
| Wang et al., *ResGuard* (arXiv 2604.03693, 2026) | An attacker who holds original/watermarked pairs can strip the mark. Defence: make the residual depend on the host image. | Defends the embedder; says nothing about disputes. |
| Nemecek et al., *Authenticated Contradictions* (CVPR 2026 Workshops, best paper) | C2PA (Coalition for Content Provenance and Authenticity) manifests and watermarks are verified separately, so they can contradict each other. | Cross-layer audit; ordering is not addressed. |
| Li et al., *Image Watermarking With Memory Across Reissuance* (arXiv 2611.23363, 2026) | "Generational stratigraphy": a publisher re-issues its own images and recovers which generation each region belongs to. | Same publisher controls every layer; **no adversarial third party**. |
| *Watermarks and Fingerprints as Soft Bindings* benchmark (arXiv 2610.04151, 2026); WARP (arXiv 2609.40031); WAVES (2024) | Large simulated benchmarks; cropping to a quarter of the image sends TrustMark and Video Seal to chance. | Simulated attacks only; no product photos; no real captures. |
| TrustMark (ICCV 2025) | Removal and re-watermarking are **built in as a feature** (TrustMark-RM). | Ownership after re-marking is not considered. |
| Screen-shooting papers (NiMark, TIACam, …) | Real phone recaptures, but only for StegaStamp / HiDDeN-type models. | No TrustMark / WAM / Video Seal; no messengers; no product photos. |

**The gap.** Re-watermarking is now a documented, generic attack (2026), and the open industry
watermarks (Adobe TrustMark, Meta WAM, Meta Video Seal) allow it by design. Nobody has published a
way for the **rightful owner to get the claim back** after someone re-marks the image: show that the
first mark is still there, read it again, and show which mark came first.

TraceMark already does all three for its own watermark:

| Mechanism | Result |
|---|---|
| Informed check | 40/40 at 1× |
| Peel-off | 35–37/40 at 1.5–2× |
| Order proof | 628/640 correct, 0/640 false claims |

The step that makes this a field-level result: make it **independent of the watermarking system**,
then **attack it adaptively**.

> These works were found through search snippets; arxiv.org was not reachable from the cloud session.
> Read the full PDFs before citing them, and check nothing newer appeared. Search alerts:
> "re-watermarking defense", "watermark ownership dispute image", "watermark embedding order".

> **Update 2026-11-24 (full texts read, `docs/related_work_check.md`).** The gap sentence above is too
> strong. Training-time defences exist: Senthuran et al. (ICLR 2026, self-re-watermarking, white-box,
> own models) and Jia et al. (arXiv 2508.17247, face forensics). Bulychev et al. already show that the
> attacker's message is readable after re-marking (hijack, bit accuracy 0.99 on WAM and Video Seal), so
> contribution 1 is an extension (TrustMark, product photos, thief ΔE, strength sweep, with intervals).
> The claim that survives: **no post-hoc, owner-side, system-agnostic forensic protocol for deployed
> open watermarks, and no embedding-order test for blind neural watermarks, was found.** Resolving a
> dispute with the original and a timestamp is classical (Craver et al. 1997/1998). The venue note on
> Nemecek et al. ("CVPR Workshops, best paper") is not in the PDF; cite it as arXiv.

## 2. The claim

**Blind watermarks cannot prove ownership once open watermarking models exist: anyone can re-mark
an image invisibly. Owner-side forensics can restore the claim for any open watermarking system.**

Working title: *Stolen, Re-marked, Reclaimed: Owner-Side Forensics Against Re-Watermarking of Open
Image Watermarks* (alternative: *Who Marked First?*).

### Contributions

1. **Measurement: ownership hijack.** For all four systems (ours v3, TrustMark, WAM, Video Seal),
   re-marking by the same system or by another system transfers the readable claim to the thief, and
   costs little:

   | Thief | Original message kept | Visible cost (ΔE) |
   |---|---|---|
   | TrustMark over TrustMark | 0/40 | 0.57 (invisible) |
   | Video Seal over Video Seal | 0/40 | 0.22 (invisible) |

   This extends Bulychev et al. from removal to **hijack**, and shows the consequence for C2PA soft
   bindings: a lookup returns the thief's manifest.
2. **Defence: an owner-side forensic protocol that works with any watermarking system.** Its inputs:
   - the clean original O;
   - the issued copy C;
   - a signed, time-stamped registration;
   - the thief's public embedder.

   Its outputs:
   - (a) the **informed check**: is C's signal present in the suspect, calibrated against decoy copies;
   - (b) **peel-off**: re-create the thief's residual, subtract it, read again;
   - (c) the **order proof**: was the thief's mark applied to C (after us) or to O?

   Each output comes with a calibrated false-claim rate. A neutral third party can verify it: anyone
   can rerun the public embedders on O and C.
3. **Adaptive attacks on the defence** (section 4). This is what makes a security claim credible.
4. **System and benchmark.**
   - Retrieve–Align–Verify improves every watermark tested by 11–30 points.
   - Product photos are a harder domain: flat areas and pure white.
   - A real-capture benchmark: screenshots, phone photos and messengers, for all four systems.

### Why it works (one paragraph for the paper)

The thief only has C = O + r_ours. Their output is S = E_t(C, m), and every operation they can
apply is computed **from C**. Without O they cannot produce E_t(O, m). So, whatever the thief's
system, the projection of S − E_t(O, m) onto E_t(C, m) − E_t(O, m) is close to 1 when the thief
started from C, and close to 0 when they started from O.

It fails only when:
- the thief has O (a leak of the clean original, which is then not our copy, and is correctly not
  claimed);
- the thief removes our residual well enough to approximate O (tested as attack A4 below);
- the thief's embedder cannot be run (closed system; then only the informed check remains).

## 3. Experiments (no training; code already has `foreign_read` / `residual` for every baseline)

**E1 – Any system as the victim.** Today the defence protects only ours. Run it on all 4 × 4
combinations:
- victim ∈ {ours v3, TrustMark, WAM, Video Seal};
- thief ∈ {same system, each other system};
- strength 1 / 1.5 / 2 / 3×, clean and JPEG q70.

Report:
- victim message read blind;
- informed check (decoys = never-issued messages of the victim system);
- peel-off;
- order proof;
- false claims.

**E2 – Scale.** 300 victim photos (100 own/ABO/COCO each, or ABO from `data/abo_negatives`) and at
least 1,000 null cases for the false-claim rate, so the 95% upper bound is ≤ 0.3%.

**E3 – Leak attribution survives re-marking.** 5 issued copies per product. The thief re-marks
one of them. Does the order proof / informed check name the right copy (sales channel)? Report the
wrong-copy rate.

**E4 – Third-party verification.** Rerun the order proof from the saved (O, C, suspect, thief system,
message) on a clean machine. It must give the same result, which proves reproducibility.

## 4. Adaptive attacks on the defence (the credibility section)

| ID | Thief's move | Expected | What to report |
|---|---|---|---|
| A1 | post-process after re-marking: JPEG 50–90, resize 0.5–0.9, 5% crop, screenshot | handled by alignment | order-proof accuracy |
| A2 | random, unknown strength 0.5–4× | strength fitted | accuracy vs ΔE |
| A3 | closed / private watermark (simulate: retrained or unknown-seed model, embedder not given to us) | peel-off and order proof unavailable; informed check still works | informed rate |
| A4 | **estimated-original attack**: denoise or regenerate C to approximate O (median / BM3D-like denoiser, SD VAE, img2img 0.1–0.3), then re-mark | the main threat | ownership and false claims vs the thief's ΔE |
| A5 | stacked re-marking ×2, ×3 (same or mixed systems), with iterative peel-off | currently 2 → 5/40; try iterative peel | rate |
| A6 | fake original (Craver): thief subtracts a pattern from S and claims the result as their original | our signed RFC 3161 timestamp predates; the order proof shows their "original" contains our C signal | argument + test |
| A7 | thief marks the leaked **clean** original | must NOT claim ours (already 0/640) | false-claim rate at scale |

**Pre-registered success criteria.** Decide these before running, and report pass or fail.

| Criterion | Target |
|---|---|
| Ownership restored, thief ΔE ≤ 2 | ≥ 90% for each victim system |
| False claims | 95% Wilson upper bound ≤ 0.5% on ≥ 1,000 null cases |
| Wrong copy (E3) | 0 |
| A4 | report the ΔE at which the claim is lost, so the thief must visibly damage the image to win |

## 4b. Pre-registered protocol and success criteria (frozen 2026-11-24, before any E1 run)

Written before any generalised defence was run. Only embed timings were measured (0.07 / 0.08 / 0.21 /
0.13 s per residual at 1024 px for ours / TrustMark / WAM / Video Seal). Anything changed after the
first pilot result goes into the **Deviations** list at the end of this section, with the reason.

### Systems and settings
- Victim V and thief T each ∈ {ours v3 (`hidden_v3_best.pt`, strength 1.0), TrustMark Q (WM_STRENGTH 1),
  WAM (scaling_w 2.0), Video Seal 1.0 (scaling_w 0.2)} = default strengths of `tests/test_baselines.py`.
- Owner message m_V(i) = `V.message(i)` / ours copy ID 1000 + i. Thief message from another seed.
- Thief strength 1 / 1.5 / 2 / 3 × the thief system's default; post-processing clean / JPEG q70.
  Thief ΔE (CIEDE2000 mean, `src.metrics.visibility`) is measured on the thief output **before**
  post-processing, against the clean original.
- Suspect = thief(C_V) for the positives; no geometry in E1/E2 (alignment is already evaluated);
  A1 adds resize / crop / screenshot with the existing retrieve-align step.

### Data (all disjoint)
- Pilot: 40 photos (20 own + 20 ABO) = the A1/B1/B2 set, used for debugging and calibration only.
- E2 positives: 300 photos not in the pilot: the remaining own photos (27) + held-out ABO + held-out
  COCO test2017 (from `data_manifests/*_eval.csv`, never seen in v3 training).
- E2 null: ≥ 1,300 distinct further photos (1,000 `data/abo_negatives` + held-out ABO / COCO).
  **Correction to section 3:** 0 false claims in 1,000 cases gives a Wilson upper bound of 0.38 %, not
  0.3 %. 0.3 % needs ≥ 1,300 independent cases (0/1,300 → 0.29 %).

### Defences (all generic over V; ours reproduces the legacy code path as a regression check)
1. **Blind:** V's own decoder reads m_V(i) exactly (`V.read_rgb(...).ok`), no defence.
2. **Informed:** z = standardised correlation of clip(S − O) with V's exact residual r_V(O, m_V), against
   **D = 50** residuals of never-issued messages of V on the same O. Claim iff z ≥ 4.
3. **Peel-off:** every foreign message read by any of the four public decoders (≠ m_V) is regenerated
   with its own system, the residuals are subtracted at scales {0.5, 1, 1.5, 2, 3, 4}, 2 rounds, then V
   reads blind again. Claim iff V's read is `ok` for the candidate product.
4. **Order proof:** thief message m_T from the public decoders (secondary run: m_T supplied by the
   thief); t = ⟨s − B, A − B⟩/|A − B|², A = T(C_V, m_T), B = T(O, m_T), thief strength fitted; z against
   **D = 50** copies of V with never-issued messages. Claim "owner first" iff z ≥ 4.
5. **Owner claim (primary)** = informed ∨ peel-off ∨ order proof. **L2 claim** = order proof only
   (only when m_T is readable).

### Null cases (the claim must NOT be made)
For each null photo O_j the owner "registered" (O_j, C_j = V(O_j, m_V(j))) but C_j was **never**
published. Null cases per photo: (a) the thief marks the leaked clean original O_j with a randomly drawn
(T, strength ∈ {1, 1.5, 2, 3}, post) (this is attack A7), (b) the clean O_j / JPEG q70 of O_j. A photo
counts as a false claim if **any** of its cases fires any defence. Unit = photo (n ≥ 1,300 per V).

### Pass / fail criteria
| ID | Criterion | Pass if |
|---|---|---|
| C1 | Owner claim (primary) restored on positives with thief ΔE ≤ 2.0, per victim system, pooled over thief systems / strengths / posts | point estimate ≥ 90 % for **each** of the 4 victims (Wilson lower bound and worst thief cell reported; no cell is dropped) |
| C2 | False claims, union of the defences, null photos | Wilson 95 % upper bound ≤ 0.5 % per victim (≤ 1 false claim in 1,300); per-defence rates, max null z and the empirical-vs-nominal calibration reported |
| C3 | E3, wrong copy: 5 issued copies per product, thief re-marks one; the copy with the highest informed z ≥ 4 is named | 0 wrong copies; correct-copy rate reported |
| C4 | A4 (estimated-original attack) | Thief win rate (our claim fails while the thief's message is read) ≤ 10 % at thief ΔE ≤ 2 for each victim; report the ΔE at which the win rate reaches 50 % and any false claim (any false claim = failure) |
| C5 | E4, third-party reproduction | 100 % of 20 saved bundles give the same decisions in a fresh process / fresh virtualenv, max \|Δz\| ≤ 0.05 (same hardware: stated limitation) |

Reported without a threshold: A1 (post-processing), A2 (unknown strength), A3 (closed watermark: only
the informed check is available), A5 (stacked 2×, 3×, iterative peel-off), A6 (fake original), the L2
claim, blind reads, and per-defence curves.

### Deviations
Each entry: date, what changed, why, and whether it was decided before or after seeing results.
1. 2026-11-24, **before any E2 run, after the E1 pilot of ours_v3 / TrustMark / WAM** (instruction of the
   author, Meeting-3 follow-up): the E2 sample sizes and the interval method change.
   - E2 positives: **150 photos per victim** (was 300). Null: **>= 1,000 photos per victim** (was
     >= 1,300). Adaptive attacks A1/A2/A4: 20 photos per victim in a pilot, then 60 per victim in E2.
   - C2 consequence: with n = 1,000 the Wilson 95 % upper bound is 0.38 % for 0 false claims and ~0.56 %
     for 1 false claim, so **C2 passes only with 0 false claims** (with n = 1,300, 1 would still pass).
   - Intervals: Wilson on pooled cells is invalid because the cells of one photo are not independent.
     C1 / C4 and every pooled rate use the **photo as the unit**: the rate is computed per photo over its
     cells, the interval is a percentile bootstrap over photos (10,000 resamples, seed 0); the worst
     cell is reported next to it. Null false-claim rates keep Wilson (one Bernoulli per photo).
   - C1 point-estimate threshold (>= 90 % per victim) and all other thresholds are unchanged.
2. 2026-11-24, **before E2**: `peel_ok` counts a blind read of the suspect itself (nothing to remove).
   This was how the code behaved in the pilot; it is written down here because "restored" is therefore
   true whenever the victim's own mark survives the thief, with or without the original.
3. 2026-11-24, **before E2**: sanity controls (wrong original, wrong copy, random / foreign thief message,
   no thief) and a null pilot (100 photos per victim, thief systems exhaustively) are run before E2.
   They only test the implementation; a failed control stops the run and the fix is listed here.
4. 2026-11-24: the E1 Video Seal pilot was restarted once under `scripts/guarded.py`
   (`caffeinate -dimsu` + restart on 25 min without progress) after the TrustMark pilot lost 5.3 h to a
   single stalled case. Rows are resumable per photo; nothing in the protocol changed.
5. 2026-11-25, **before E2, after seeing the first sanity run** (`output/owner_forensics/sanity_v1/`): the order
   proof gets a **thief-presence / message-specificity gate**. Sanity v1 failed on three of four victims:
   (a) claim variant with a random or foreign thief message still gave z >= 4 (TrustMark 2/10, Video Seal 6/10
   and 1/10 on the hard base) and with no thief at all z was 7-25 for every system; (b) one TrustMark decoder
   false read on a clean copy let the read variant fire (ours_v3, 1 photo). Cause: t = <S-B, A-B>/|A-B|^2
   is about 1 whenever the owner's residual is in S, whatever the thief did, so the proof cannot show that
   the thief's residual is present or that the message is right.
   - Gate: a(m) = <S-C, T(C,m)-C> / |T(C,m)-C|^2 (the owner holds C); z_pres = (a(claimed) - mean a(decoy)) /
     sd a(decoy) over **24** never-used messages of the same system. The order proof reports
     **min(z_order, z_pres)**; it fires iff both >= 4. Prototype (10 photos x 4 systems x 1x/2x, clean and
     JPEG q70): true message z_pres 6.0-33.8, random message <= 2.3, S = C exactly 0, thief on the leaked
     original (A7) 4.2-15.5 (the gate lets it through; the order test says "thief first").
   - Pilot E1 results above were computed WITHOUT the gate (`presence_gate=False` reproduces them). Pilot
     positives are not recomputed; E2 and everything after use the gate; the recall cost is measured in E2.
   - The sanity run is repeated from scratch; the null pilot and adaptive pilot start only if all four say
     SANITY OK. The gate can only remove claims, never add them, so C2 (false claims) cannot get worse.
6. 2026-11-28, **decided by the author after the pilot (E1, sanity v2, null pilot, adaptive pilot), before any E2
   data**: C2 stays as registered: z >= 4, D = 50 decoys, rule "0 false claims in >= 1,000 null photos per
   victim". Decoys are NOT raised. Why this is written down: under a t(49) null the per-test tail is
   P(z >= 4) = 1.07e-4 (normal 3.2e-5), so with about 6,000 null tests per victim 0.64 false claims are
   expected and P(0) is about 53 %: the registered C2 passes only about half the time even if the procedure is
   calibrated. Therefore, next to the pass/fail:
   - per-test and per-photo false-claim rates with Wilson upper bounds;
   - observed vs expected number of z >= 4 under t(49) (Poisson);
   - a QQ plot of all null z against t(49);
   - every null test's z values, decoy count and test count are logged (`output/owner_forensics/e2_null/`).
   The deployed app uses 500 decoys (tail 3.7e-5 per test); the pilot control fire (ours_v3, SD img2img 0.2,
   photo 241, TrustMark thief 1x, order-proof z = 4.06, thief dE 8.97) is reported as it happened.
7. 2026-11-28, **before E2 data**: TrustMark variant sweep. The defender tries the TrustMark Q, B, C and P
   decoders on every suspect and regenerates only with the variants whose own decoder reads a valid message
   (none read: Q, the default, as before). Every extra test this creates is counted in the null denominators,
   and the E2 nulls run exactly this final defence. The primary order proof is unchanged; the post-processing
   tolerant order proof stays secondary (reported for WAM, where it matters).
8. 2026-11-28, **before E2 data**: A4 gets two milder estimated-original attacks (SD img2img 0.05 and a
   weaker NL-means), parameters fixed on pilot photos only, target thief dE about 1.5-2, then frozen
   (`docs/e2_a4_params.md`). E2 A4 uses NL-means, weak NL-means, SD VAE, img2img 0.05 / 0.1 / 0.2 (img2img 0.3
   is dropped: the pilot already shows it removes everything). If no E2 cell reaches dE <= 2, C4 is reported as
   "not testable: every estimated-original attack tested costs dE > 2".
9. 2026-11-28, **order and budget** (hard stop for compute 11 Dec 23:59, tables and figures 12-13 Dec, freeze
   14 Dec): a. nulls, 4 victims (1,000 photos each, 6 tests per photo, final defence); b. positives, 150 photos
   per victim, the first 10 photos per victim are timed and if the projection for all positives is over 4 days
   it switches to 100 per victim (logged); c. E3 (wrong copy) and E4 (reproduction bundles); d. A4 on 40
   photos per victim (pilot photos excluded); e. A1/A2 at 60 photos per victim only if time remains, otherwise
   the 20-photo pilot results are final for A1/A2 and reported as such. The stages are chained automatically
   and logged in `output/logs/owner_forensics/status.txt`. The chain pauses only if a sanity control fails, the
   guarded runner cannot recover after 2 restarts, free disk drops below 10 GB, or a stage's projection passes
   11 Dec. A false claim in the nulls is recorded and the run continues.
11. 2026-11-30, **effect-size gate on the order proof (decided before any WAM- or Video Seal-victim null result
   was looked at; the ours_v3 and TrustMark nulls informed it)**. Cause: 3 / 1,000 ours_v3 null photos and 2 / ~890
   TrustMark photos had an order-proof false claim (WAM thief 4 of 5, Video Seal 1 of 5, z 4.02-4.30). In the four cases
   re-run (`scripts/diag_order_tail.py`, 5 + 1 photos) the thief's message was read exactly, the strength fitted
   correctly and t of our copy was ~0 (-0.001, 0.030, 0.079): the thief marked the clean original, the test only found
   that our copy sits 4 SD above decoys whose own t values are tiny (and, for WAM, right-skewed; WAM nulls SD 1.09,
   3 events at z >= 4 vs 0.11 expected under t(49), Poisson p 0.0002; the other thieves fit t(49)).
   - **Rule:** claim "ours first" only if z_order >= 4, z_pres >= 4 **and t >= 0.25** (t with the fitted thief
     strength; t = 1 if the thief marked our copy, 0 if the leaked original). Implemented as `owner_forensics.T_MIN`,
     `Evidence.order_read_gated / order_claim_gated / restored_gated`, `owner_forensics.order_gate(z, t)` for logged
     values. **0.25 is fixed and will not change whatever the new events show.** Margin: in the E1 pilot every
     fired order proof had t >= 0.38 (5th percentile 0.59-0.80 by thief; reported again in the final tables).
   - **The registered rule stays primary and is reported unchanged**; the gated rule is reported next to it
     everywhere (nulls, positives, A1/A2/A4 where t is logged: the null runs write `<victim>_t.csv`, the adaptive
     runs have `order_read_t / order_claim_t` columns). E2 nulls of ours_v3 and the first ~890 TrustMark photos have no
     logged t; it is recomputed for every test with z >= 3 (`scripts/null_e2_fill_t.py`) and the gate counts only
     those (a test with z < 3 cannot reach z >= 4).
   - **Validation:** the WAM and Video Seal victim E2 nulls are a fresh test of the gate for those victims. For
     ours_v3 and TrustMark: fresh nulls on new photos used nowhere before (1,000 for ours_v3, the first 300 of them for
     TrustMark), run after the positives and E3/E4 and before A4 (`data_manifests/owner_forensics_e2fresh.csv`).
     Positives: recall of both rules.
   - **Budget:** if the fresh nulls push the plan past 11 Dec, the Video Seal A4 photos are cut first (to 20-30);
     the two mild A4 variants stay for C4.
12. 2026-12-03, **final compute plan (decided before any Video Seal positive, E3, E4 or fresh-null data):**
   - **Order, in the chain:** (1) Video Seal positives, 150 photos; (2) fresh nulls for ours_v3 only, 1,000 new
     photos used nowhere before; (3) E3 (wrong copy), capped at 8 h in total (2 h per victim, as many photos as fit,
     a prefix of one fixed random permutation of the e2pos manifest, at most 200 photos); (4) E4 reproduction bundles.
     In the chain file the order is positives -> E3 -> E4 -> fresh nulls; the content is the same.
   - **Cut:** the TrustMark fresh nulls (TrustMark's gated result is reported with the note "gate derived on these
     data"); all of A4 including the mild variants (C4 is reported as "not testable at dE <= 2; every pilot
     estimated-original attack cost dE >= 2.7"); A1/A2 at scale (the pilot results stand, as agreed).
   - **Informed check:** unchanged. Its false claims (WAM victim photo 439, Video Seal victim photo 861) are reported
     next to the number expected for 50 decoys (t(49) tail, about 1e-4 per test), with the note that the app uses 500
     decoys.
   - **E3 sampling:** `tests/test_owner_copies.py` now takes the first N photos of a fixed permutation (seed 5151)
     instead of a sorted random sample of size N, so that a run stopped by the time budget is still a random subset
     (`TIME_BUDGET_H`). No E3 row existed when this changed.
   - **Final report:** one table per criterion C1-C5 with the registered and the gated rule side by side; the t-gap
     figure (null tests with z >= 3 against fired positives, gate at 0.25); then the chain and caffeinate are stopped.
   - **Deadlines:** unchanged (compute stop 11 Dec 23:59).

## 5. Real-world benchmark (with the capture protocol)

Add 10 photos each protected by TrustMark, WAM and Video Seal to `data/real_world`, next to the v3
set. Capture them with the same protocol: screenshots, phone photos, WhatsApp, Telegram. Score each
system with its own decoder, blind and with Retrieve–Align–Verify. To check against the literature:
the first real-capture comparison of open industry watermarks on product photos.

## 6. Timeline

| When | What |
|---|---|
| Nov 24 – Nov 30 | E1 pilot on 40 photos; full-text reading of the related work; fix the success criteria |
| Dec 1 – Dec 7 | E2 at scale + E3; adaptive attacks A1, A2, A4, A7 |
| Dec 8 – Dec 14 | A3, A5, A6, E4; real captures (you) incl. 4 systems |
| Dec 15 – Jan 31 | Thesis chapters (this becomes the core of chapters 6.5 and 7); paper draft in parallel |
| Feb 2027 | Defence. Then: arXiv preprint + submission (with supervisor, after P&G / patent check) |

## 7. How this changes the thesis

The thesis story changes from:

> "I built a watermarking system and it works well"

to:

> "Open watermarks can be hijacked invisibly. I show that for four systems and give the owner a
> calibrated way to win the dispute."

Chapter 6 gets one headline table: victim × thief × defence. Chapter 7 states the limit honestly:
- a thief with the clean original, or with a closed system, can only be answered by the informed
  check and the signed timestamp.
