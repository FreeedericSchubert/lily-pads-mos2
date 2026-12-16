# 1.24 Defect states in MoS₂ by C-AFM — drift correction, defect tracking, I–V

*Draft, AI-assisted (Claude). Numbers are from the current pipeline run; check before use.*

## Data
Public challenge data (UC Merced, Box link in the challenge README): 327 Igor `.ibw` files,
256 × 256 px, contact-mode C-AFM, channels Height / Deflection / ZSensor / Current, trace + retrace.
Sample bias from the note field `SurfaceVoltage`, −2.0 … +2.0 V in 0.1 V steps, 2 scans per bias.

| group | datasets | field | pixel | sweep | time |
|---|---|---|---|---|---|
| A | DS1 + DS2 | 86 nm | 0.336 nm | DS1 +2→−2 V, DS2 −2→+2 V | 15:25–16:17 |
| B | DS3 + DS4 | 10 nm | 0.039 nm | DS3 +2→−2 V, DS4 −2→+2 V | 17:56–18:48 |

DS1 lacks one +2.0 V scan (MoS2_0024). DS1/DS2 image the same area, as do DS3/DS4,
so each group is processed as one 163/164-frame movie.

## Pipeline
```
python load_data.py          # .ibw -> data/ds{1..4}.npz (current + height, bias, time, offsets)
python drift.py A ; python drift.py B
python track.py A ; python track.py B
```
Python env: the project `.venv` (numpy, scipy, scikit-image, matplotlib, igor2).

1. **Drift (`drift.py`)** — pose-graph least squares over all frames. Observations:
   absolute and pairwise (lag ≤ 2) cross-correlation matches on a sign-invariant defect
   feature (|∂/∂x| of the smoothed current, each line scaled by its own spread: line offsets
   and line gains cancel, and defects that flip contrast with bias still match); in group B
   also pairwise matches on the atomic lattice (band-pass at the MoS₂ (10-10) spacing, 0.274 nm,
   search window < half a lattice constant); a smoothness prior in time (second difference)
   bridges the biases where no defect is visible. Peaks are searched only near the current
   estimate (the global maximum often lies on stripe artefacts); outliers > 4σ are dropped.
   **Hidden-bias frames**: in A, 65 frames (−1.6 … −0.6 V and around −2 V) have no match.
   Height, Deflection and ZSensor were tested as extra registration channels and carry no
   features (lag-1 NCC 0.02–0.1 in every frame); the current itself has none there either
   (0.03–0.07, vs 0.87 at visible biases). Drift is therefore unobservable in those frames and
   is interpolated. The interpolation is calibrated, not assumed: the prior strength is chosen
   by cross-validation (drop every match touching a block of 20 matched frames in A, 4 in B;
   predict the dropped matches; grid 0.003–3 nm/min²). Both groups have a clear optimum at
   0.1 nm/min². Prediction error over a 20-frame gap is 0.12 nm rms in A. Per-frame 1σ comes
   from the least-squares covariance, scaled by the cross-validated rms z (1.0 in A, 1.38 in B).
   Result: drift 1σ ≤ 0.23 nm everywhere, ≤ 10 % of a defect radius (`drift_sigma_nm` in the
   JSON, grey band in `drift_*.png`).
2. **Detection (`track.py`)** — per frame a signed z-map (feature-masked line flattening,
   Gaussian σ = 0.8 nm, divided by the noise of the same filter on (trace − retrace)/2), aligned.
   Score = max over sliding bias windows (2 biases × 2 scans) of mean |z|, so a defect visible in
   any bias range counts. Defects = score peaks above median + 6 robust σ of the score map, seen in
   ≥ 2 windows, compact (aspect ≤ 2.5). No prior positions or biases.
3. **Tracking + I–V** — per frame the drift-predicted position; where the defect is visible,
   the local extremum confirms it. Defect current = mean in a disk of the measured half-width radius,
   background = annulus 1.5–2.5 r (other defects masked), trace and retrace separately.
   **Current offset** subtracted per dataset: the median current of its 0 V scans
   (DS1 −20.8, DS2 −19.7, DS3 −19.7, DS4 −19.3 pA). The offset is stable within ±1 pA over 3.5 h,
   equal for trace and retrace, and DS2/DS4 sit flat at this level from −0.1 to +0.2 V. ΔI is
   unaffected. The relative contrast and the absolute currents at negative bias change: the
   reverse-bias plateau is −0.04 nA, not −0.06 nA.
   **Error bars** (standard error of the mean contrast per bias): trace and retrace share line
   noise, so one scan (T+R averaged) is one sample, n ≈ 4 per bias (2 repeats × 2 sweeps).
   Larger of (a) scatter between scans / √n, which includes tip changes and sweep hysteresis, and
   (b) a spatial null: the same disk−annulus statistic at 40 random defect-free spots of each
   scan, / √n. (a) dominates: median 1.1–1.4 pA in A vs 0.2 pA for (b). In B there are no
   defect-free spots, so only (a) is used (median 0.5 pA). With n = 4 the error itself is
   uncertain by about ±40 %.
   **Relative contrast** (I_def − I_bg)/|I_bg| per scan (4th panel of `iv_*.png`, JSON
   `relative_contrast_pct` [mean, err]): tip-state changes scale defect and background current
   alike and cancel. At +1 … +2 V the signal-to-noise ratio rises from ≈ 2.5 (absolute ΔI) to 6–20.
   It is left out where |I_bg| < 5 pA (near zero current).
   Examples (offset-corrected): A D0 −38 ± 5 % at +1 V and −20 ± 3 % at +2 V; D1 −58 ± 5 % and
   −38 ± 3 %; B −43 ± 2 % and −18 ± 5 %; at −0.4 V D0 +16 ± 5 %, D1 +36 ± 3 %, B +13 ± 3 %;
   at −2 V D0 −27 ± 6 %, D1 −10 ± 2 %, B −4 ± 1 %. The strongest suppression is at +0.8 … +1 V:
   the background current switches on at a lower bias than the defect, i.e. the defect shifts the
   conduction onset up by ~0.1–0.2 V.
4. **Flags** — *hidden*: |z| < 3 (centre vs ring, in units of the frame's background spread);
   *position not confirmed*: local extremum > r/2 from the prediction; *outside frame*: drifted out;
   *contrast < 2 err*: contrast below twice its error, tested on the relative contrast where it
   is defined, else on the absolute one. This is the statistical "indistinguishable from the
   surroundings" flag. *hidden* is the image-based one. In B, where no defect-free area exists,
   *hidden* is conservative: the contrast test still resolves the defect at −2.0 / −1.9 V
   and at +0.1 … +0.9 V. In A this independent test agrees with the *hidden* flag to within
   ±0.1–0.2 V at the band edges; indistinguishable ranges (contrast < 2 err): D0 −1.7 … −0.6 V and
   0 V; D1 −1.5 … −0.6 V and 0 V; B −1.8 … −0.6 V and 0 V. The enhanced current at −0.5 … −0.3 V
   (A, both defects) and −0.5 … −0.1 V (B) passes it.

## Results (group A; figs/drift_A.png, detect_A.png, iv_A.png)
- **Drift**: 6.0 nm (y) × 5.3 nm (x) over 52 min, smooth; match residuals 0.9–1.6 σ; 1σ ≤ 0.23 nm.
  B: 2.9 × 1.35 nm; lattice-step residual 1.1 σ.
- **Detection**: exactly 2 defects, score 120 and 50 vs median 6; stripe artefacts at the
  top-right edge rejected by the robust threshold. Half-width radii 3.0 and 2.35 nm.
- **Contrast vs bias (both defects alike)**:
  - +0.5 … +2.0 V: current suppressed, ΔI ≈ −1 nA at +2 V (background ≈ 3–6 nA);
  - −0.6 … −0.3 V: current *enhanced* (positive contrast, z ≈ +10, ΔI ≈ +5–10 pA): candidate
    bias range for an in-gap state;
  - −1.6 … −0.8 V and ~0 V: hidden (|z| < 3);
  - −2.0 … −1.7 V: suppressed again (D0 shows a dark core with a bright rim at −2 V).
- **Hysteresis**: the down sweep (DS1) carries more current than the up sweep (DS2) at
  positive bias, on defect and background alike → time/tip-state drift; contrast ΔI agrees
  between sweeps within the error bars.

## Results (group B; figs/drift_B.png, detect_B.png, iv_B.png)
- The 10 nm field is filled by one feature, so no score peak exceeds the robust threshold
  (no defect-free area to set it). Fallback: per bias window, fit Gaussian + plane to the aligned
  current; keep windows with |A| > 2 sd, R² > 0.3, width not at its bound, centre in one cluster.
- 42 of 81 windows agree: centre (80, 92) px ± 0.25 nm, half-width **3.04 nm** (A's D0: 3.02 nm).
  Agreeing windows: −1.1 … −0.1 V and +0.6 … +2.0 V. Same defect type as in A, possibly the same
  defect (B's stage offset is ~37 nm from A's; unproven after 1.5 h of drift).
- Contrast: suppressed at +1 … +2 V (ΔI ≈ −0.5 nA at +2 V), enhanced at −0.6 … −0.3 V, hidden at
  −2.0 … −0.9 V and −0.1 … +0.9 V. The hidden bands are wider than in A: with no defect-free area,
  the visibility noise is measured on the whole frame, defect included (conservative).

## Open
- Normalised dI/dV, (dI/dV)/(I/V), defect classification.
- A ~1.5 px step in the drift at the DS1→DS2 boundary (frame 80) is taken as real (absolute
  matches on both sides agree); the smoothness prior is not cut there.
