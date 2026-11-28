# E2 A4 parameters (deviation 8, fixed on pilot photos only)

Pilot photos (manifest indices): [2, 6, 13, 36, 104, 106]. dE = CIEDE2000 mean vs the clean original; 'thief output' = the estimate of C marked by each of the four systems at 1x and 2x (mean over 6 photos x 4 systems x 2 strengths).

| attack | dE of the estimate alone | dE of the thief output (mean) | min / max over thief systems and strengths |
|---|---|---|---|
| nlmeans_h0.75 | 1.37 | 2.23 | 0.62 / 7.21 |
| nlmeans_h1.0 | 1.38 | 2.23 | 0.62 / 7.24 |
| nlmeans_h1.5 | 1.41 | 2.24 | 0.61 / 7.30 |
| nlmeans_h2.0 | 1.44 | 2.26 | 0.61 / 7.34 |
| nlmeans_h3 (pilot, strong) | 1.52 | 2.31 | 0.62 / 7.29 |
| img2img0.05 | 3.13 | 3.74 | 2.07 / 10.15 |

**Chosen weak NL-means: `nlmeans_h0.75`** (thief output dE 2.23, target 1.5-2; closest candidate to 1.75). Frozen: strong NL-means stays h = hColor = 3 (pilot), SD VAE and img2img 0.1 / 0.2 unchanged, img2img 0.05 as given (its dE is whatever the 512 px round trip costs; reported, not tuned). img2img 0.3 is dropped from E2.
