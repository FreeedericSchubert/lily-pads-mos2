# Lily Pads on MoS₂: finding defects and the halo around them in a C-AFM bias series

ML for Microscopy Hackathon 3, challenge 1.24 (data: K. Sutherland, UC Merced).
*AI-assisted (Claude); numbers come from the files in `results/`.*

**This branch adds work done after the hackathon (Dec 21–22):** the defect pipeline adapted to KPFM and run on more public data
([Transfer test](#transfer-test-on-another-bias-series-dataset-transferkpfm_testpy-transferout)), and an analysis of the reverse-bias edge ([Open](#open)).
The submitted version is on [`main`](https://github.com/FreeedericSchubert/lily-pads-mos2/tree/main); the summary and the supporting information are unchanged.

**Summary (2 pages): [paper/summary.pdf](paper/summary.pdf)** · supporting information (methods, all figures): [paper/si.pdf](paper/si.pdf) · run everything: `./run_all.sh`

![summary figure](paper/summary_fig.png)

## What this does
From 327 raw conductive-AFM current maps (sample bias −2 … +2 V, two areas) to an I–V curve with
error bars for every defect and its background, without prior defect positions or biases.

| step | result |
|---|---|
| Drift | 6 nm over 52 min; 1σ ≤ 0.28 nm (panel b), with the error of the 65 feature-less frames measured on held-out gaps of the same length. That error estimate is checked against simulated drift (ratio 0.8–1.3) |
| Detection | exactly two defects in the 86 nm area, one in the 10 nm area; found again by unsupervised clustering of pixel spectra (panels a, e) |
| I–V contrast | defect/background ratio formed per scan, independent of tip changes (panel d) |
| Forward bias | defect carries 35–69 % less current than the undisturbed surface; apparent barrier 13–29 meV higher, same ideality |
| Plateau, −1.5 … −0.8 V | no contrast at all; defects flagged as hidden |
| Below −1.7 V | the only range with more current at the defect; explained by a constant factor on the local turn-on (×1.6 for D0), no separate defect channel needed (`reverse_edge.py`) |
| Halo | each defect disturbs the current out to 10–16 nm, five times its visible radius |
| Transfer | on a public KPFM gate-bias series: alignment and pixel clustering reproduce published curves (panel f); the defect pipeline (detection, tracking, flags, per-spot contrast curves) runs with KPFM-specific background handling and finds 13 spots, 9 off region edges (`transfer/kpfm_defects.py`); also run on 3 more samples of that record and on two other public KPFM sets (`transfer/kpfm_more.py`): it finds real spots where they are visible and nothing on a light–dark series without local spots, but 50 µm device maps (98 nm px, 3 biases) give mostly texture |
| Ground truth | on simulated series with planted defects (`synth.py`): 3 of 5 found in 5 of 5 runs, no false detection, ratio curves right to 0.02 in ln ρ. A second search with a threshold per bias window also finds the planted reverse-bias-only defect (5 of 5); on the real data it finds no further defect. A faint defect (−5 %) is missed |

**Tested against known truth.** The real data have no ground truth, so the workflow was also run
unchanged on five simulated bias series with planted defects, known drift and the noise of area A
(`python synth.py`, [details below](#test-against-ground-truth-simulated-series-synthpy-figssynthpng-resultssynthjson)):

![tests on simulated data](figs/synth.png)

*One of the five series. Top: a simulated frame, true and recovered drift, score map with planted
(dashed) and detected (cyan) defects. Middle: recovered ln ρ (red) against the truth (black) for the
planted defects; T4 and T5 are missed by the default detection. Bottom: the three fixes that
followed: a search with a threshold per bias window also finds T4, the drift error estimate now
covers the true error in frames without a match, and the error bars of ln ρ include sample texture.*

| test on five simulated series | result |
|---|---|
| strong defects (T1–T3) | found 5 of 5 times, position within 0.35 nm, no false detection |
| ratio curves | rms error 0.016–0.026 in ln ρ; right sign at 405 of 414 bias points, wrong at none |
| reverse-bias-only defect (T4) | missed by the default detection, found 5 of 5 times by the window search |
| faint defect (T5, −5 %) | missed by both |
| drift | error 0.10–0.21 nm with a visible feature, 0.33–0.75 nm without; error / estimate there 0.8–1.3 |
| error bars of ln ρ | error / estimate 0.9–2.6 (median 1.3) with the texture term |

**Limitations:** three defects are too few for defect types or a classifier. The sweep stops at
−2 V, so the excess below −1.7 V could be the flank of a peak or the onset of conduction. In
simulation, defects weaker than about 5 % are missed and the error bars remain about 1.3 times too
small. The 10 nm area B lies inside a defect's halo, so its contrasts are underestimated and it
cannot be linked to the defects of area A.

**Where to look:** per-defect numbers in `results/defects_*.json` and `results/spectro_*.json`,
figures in `figs/`, checks of robustness in `results/checks.json`, test against simulated ground
truth in `results/synth.json`. The sections below give the
method and every number in detail.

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

## Reproduce
```
pip install -r requirements.txt
./run_all.sh
```
`run_all.sh` downloads the raw files from the public Box folder (`get_data.py`, 327 files, 702 MB,
about 3 min), packs them and runs every step below; packing and analysis take about 9 min on
4 cores, of which 5 min are the simulated series.
Set `MOS2_DATA` to reuse an existing copy of the raw files and `PYTHON` to choose the interpreter.
Tested on Dec 17 in a clean clone without any result files (last time at commit `70e2271`, with the
raw files reused through `MOS2_DATA`): all 16 `results/**/*.json` files and all arrays in
`results/*.npz` come out identical to the committed ones (Python 3.12, versions in
`requirements.txt`).

## Pipeline
```
python get_data.py           # raw .ibw from Box -> raw/ (file list with sizes: box_files.tsv)
python load_data.py          # .ibw -> data/ds{1..4}.npz (current + height, bias, time, offsets)
python drift.py A ; python drift.py B
python track.py A ; python track.py B
python spectro.py A ; python spectro.py B   # dI/dV, normalised conductance, pixel-spectrum map
python spectro.py A far                     # same, background = far field instead of annulus
python drift.py A cut ; python drift.py B cut   # test variant for checks.py (prior cut at the pause)
python checks.py                            # robustness, B vs A, halo of B, drift step, reverse-bias edge
python diode.py A ; python diode.py B       # diode reading of the forward-bias I-V
python paper/summary_fig.py                 # figure of the 2-page summary (paper/summary.tex)
```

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
   Result: drift 1σ ≤ 0.28 nm everywhere (0.23 nm from the model alone; the held-out error of each feature-less stretch is added, see the simulated test), ≤ 12 % of a defect radius (`drift_sigma_nm` in the
   JSON, grey band in `drift_*.png`).
2. **Detection (`track.py`)** — per frame a signed z-map (feature-masked line flattening,
   Gaussian σ = 0.8 nm, divided by the noise of the same filter on (trace − retrace)/2), aligned.
   Score = max over sliding bias windows (2 biases × 2 scans) of mean |z|, so a defect visible in
   any bias range counts. Defects = score peaks above median + 6 robust σ of the score map, seen in
   ≥ 2 windows, compact (aspect ≤ 2.5); peaks with no saddle between them count as one defect.
   No prior positions or biases.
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
   0 V; D1 −1.5 … −0.6 V and 0 V; B −1.8 … −0.6 V and 0 V. The positive signed contrast (smaller |I|, see the sign note below) at −0.5 … −0.3 V
   (A, both defects) and −0.5 … −0.1 V (B) passes it.

## Results (group A; figs/drift_A.png, detect_A.png, iv_A.png)
- **Drift**: 6.0 nm (y) × 5.3 nm (x) over 52 min, smooth; match residuals 0.9–1.6 σ; 1σ ≤ 0.28 nm.
  B: 2.9 × 1.35 nm; lattice-step residual 1.1 σ.
- **Detection**: exactly 2 defects, score 120 and 50 vs median 6; stripe artefacts at the
  top-right edge rejected by the robust threshold. Half-width radii 3.0 and 2.35 nm.
- **Contrast vs bias (both defects alike)**:
  - +0.5 … +2.0 V: current suppressed, ΔI ≈ −1 nA at +2 V (background ≈ 3–6 nA);
  - −0.6 … −0.3 V: signed contrast positive (z ≈ +10, ΔI ≈ +5–10 pA). The current is negative
    here, so the defect carries *less* current in magnitude: the reverse current also switches on
    later at the defect (corrected Dec 17; an earlier draft called this "enhanced");
  - −1.6 … −0.8 V and ~0 V: hidden (|z| < 3);
  - −2.0 … −1.7 V: signed contrast negative, i.e. |I| is *larger* at the defect (D0 +26 ± 6 % at
    −2 V): the only bias range with excess defect current (see step 5).
- **Hysteresis**: the down sweep (DS1) carries more current than the up sweep (DS2) at
  positive bias, on defect and background alike → time/tip-state drift; contrast ΔI agrees
  between sweeps within the error bars.

## Results (group B; figs/drift_B.png, detect_B.png, iv_B.png)
- The 10 nm field is filled by one feature, so no score peak exceeds the robust threshold
  (no defect-free area to set it). Fallback: per bias window, fit Gaussian + plane to the aligned
  current; keep windows with |A| > 2 sd, R² > 0.3, width not at its bound, centre in one cluster.
- 42 of 81 windows agree: centre (80, 92) px ± 0.25 nm, half-width **3.04 nm** (A's D0: 3.02 nm).
  Agreeing windows: −1.1 … −0.1 V and +0.6 … +2.0 V. Same defect type as in A, possibly the same
  defect (B's stage offset is ~37 nm from A's; not shown, see Checks).
- Contrast: suppressed at +1 … +2 V (ΔI ≈ −0.5 nA at +2 V), positive signed contrast (smaller |I|) at −0.6 … −0.3 V, hidden at
  −2.0 … −0.9 V and −0.1 … +0.9 V. The hidden bands are wider than in A: with no defect-free area,
  the visibility noise is measured on the whole frame, defect included (conservative).

## Spectroscopy (`spectro.py`; figs/spectro_*.png, pixelmap_*.png, results/spectro_*.json)
**Sign note.** `track.py` reports the signed contrast (I_def − I_bg)/|I_bg|. At negative bias the
current is negative, so a positive contrast means a *smaller* current magnitude. Below, everything
is in terms of ρ = I_def/I_bg (ρ > 1: more current at the defect, for either polarity).

- **Tip-independent comparison.** Tip-state changes multiply defect and background current alike,
  so ρ is formed per scan and then averaged. From it: NDC_def − NDC_bg = V·d ln ρ/dV
  (NDC = (dI/dV)/(I/V), normalised conductance) and the shift of the defect I–V along the bias
  axis, ΔV = −ln ρ / (d ln|I_bg|/dV). Errors: bootstrap over the ~4 scans per bias (2000 draws,
  × √(n/(n−1))). dI/dV: Savitzky–Golay, 5 points, 2nd order.
- **Bias ranges** (≥ 2σ on ≥ 2 neighbouring biases):

  | defect | excess current (ρ > 1) | suppressed (ρ < 1) | ln ρ at −2 V | ln ρ at +1 V |
  |---|---|---|---|---|
  | A D0 | −2.0 … −1.8 V | −0.5 … −0.4, +0.5 … +2.0 V | +0.24 ± 0.05 | −0.47 ± 0.04 |
  | A D1 | −2.0 … −1.6 V | +0.6 … +2.0 V | +0.09 ± 0.02 | −0.86 ± 0.02 |
  | B D0 | −2.0 … −1.9 V | −0.5 … −0.4, +0.8 … +2.0 V | +0.04 ± 0.01 | −0.57 ± 0.04 |

  Excess normalised conductance at the defect at −2 V: +1.8 ± 0.9 (D0), +0.9 ± 0.4 (D1),
  +0.3 ± 0.2 (B). **Candidate range for defect-state-assisted conduction: sample bias ≲ −1.7 V**,
  where the reverse current leaves its plateau earlier at the defect. (Update Dec 22: a constant
  factor on the background's own turn-on explains it, see Open.) The range ends at the edge
  of the sweep, so no peak position can be given. This is a conduction signature, not proof of an
  in-gap state (no dI/dV peak inside a flat gap is resolved).
- **Plateau, −1.5 … −0.8 V:** ρ = 1 within 0.2–0.6 % for all defects, at −30 … −36 pA. A current
  that does not depend on position is not set by the local tip–sample junction (it is limited
  elsewhere in the circuit). "Hidden" there says nothing about the defect's states.
- **Forward bias:** the defect I–V is shifted to higher bias. Disk average: ΔV = +0.08 V (D0,
  single-bias error 0.13 V), +0.18 V (D1, 0.2 V), +0.10 ± 0.05 V (B). Onset map (bias at which the
  aligned current crosses 100 pA): defect cores +0.19 V (D0) and +0.30 V (D1) above the background
  (0.66 V, spatial sd 0.05 V); B core +0.17 V above the frame median. The absolute onset differs
  between A and B (0.66 vs 1.11 V, later session, other tip state); only differences within one
  group are meaningful.
- **Unsupervised pixel map** (no positions used): aligned z-cube, 41 biases per pixel → arcsinh →
  PCA (2 components hold 92 % in A, 90 % in B) → k-means, k by silhouette. A: k = 3; one class
  (13 % of the area) contains both disks completely, the other two split the background into a left
  and a right half along a slow current gradient (|z| ≲ 2, not a defect). B: k = 2, defect vs rest.
  The detected defects are thus recovered by an independent method, as one spectral class.
- **Halo — the annulus is not true background.** Radial profile of ln(I(r)/I_far) at +1 … +2 V
  (far field ≥ 6 r): core −0.57 (D0) and −0.97 (D1), i.e. −43 % and −62 %; the 1.5–2.5 r annulus
  is still at −0.20 and −0.24 (−18 %, −21 %). The current returns to within 5 % of the far field
  only at 16 nm (D0) and 10 nm (D1). So the disk-vs-annulus contrasts above *underestimate* the
  contrast to the undisturbed surface, and each defect disturbs an area ~5× its half-width radius
  (as expected for a charged defect bending the bands around it; interpretation, not tested).
  In B (10 nm field) the whole frame lies inside this halo.
- **Far-field background (group A; `spectro.py A far`, figs/spectro_A_far.png).** Background =
  pixels ≥ 6 r from every defect, on the scan lines that cross the defect disk (line offsets and
  gain jumps still cancel). Current of the defect relative to the undisturbed surface, from ln ρ:

  | bias | D0 annulus | D0 far field | D1 annulus | D1 far field |
  |---|---|---|---|---|
  | −2.0 V | +26 ± 6 % | +77 ± 28 % | +10 ± 2 % | +16 ± 1 % |
  | −0.5 V | −13 ± 6 % | −21 ± 8 % | −31 ± 8 % | −35 ± 10 % |
  | +1.0 V | −38 ± 2 % | −59 ± 2 % | −58 ± 1 % | −69 ± 1 % |
  | +2.0 V | −20 ± 3 % | −35 ± 1 % | −38 ± 2 % | −48 ± 2 % |

  The contrast against the far field is 1.2–3 times the annulus value, and the forward bias shift
  roughly doubles (D0 +0.20 V, D1 +0.28 V, weighted over +0.5 … +2 V; single-bias errors 0.2–0.3 V).
  Excess normalised conductance at −2 V: +5.3 ± 2.7 (D0), +1.3 ± 0.3 (D1).
  **Systematic:** in the plateau, where the annulus gives ρ = 1, the far field gives ln ρ = −0.027
  (D0) and +0.012 (D1): the slow current gradient across the field enters at the 1–3 % level.
  Far-field contrasts below ~3 % are therefore not meaningful; the automatic ranges
  "suppressed −1.5 … −0.7 V" (D0) and "excess down to −0.9 V" (D1) in the JSON are this gradient.
  The annulus remains the better null test, the far field the better amplitude.
- **Same defect type?** ln ρ(V) of D0 and D1: correlation 0.98; D1 = 1.67 × D0. Identical curves
  are rejected (χ² = 900, 31 biases); a pure scaling fits marginally (χ² = 50, 30 dof, p = 0.012):
  D1 is stronger at forward bias but weaker at −2 V. Same bias pattern, different strength; with
  three defects no classifier is trained.

## Diode reading of the forward bias (`diode.py`; figs/diode_*.png, results/diode_*.json)
What does the 0.1–0.3 V bias shift mean physically? Model: a diode with series resistance,
V = n·kT/q·ln(I/I₀) + R_s·I, fitted per sweep to defect, annulus and far field (+0.3 … +1.9 V;
+2.0 V left out, the first scans of the series lie below the 1.9 V current). T = 295 K assumed.
- **The absolute parameters belong to the tip, not to the sample.** Ideality n = 6.0–6.4 in the
  down sweep and 9.9–10.5 in the up sweep of area A (7.2–8.2 in B). R_s = 83–123 MΩ in the down
  sweep; in the up sweep the fit returns a negative R_s, i.e. the model does not describe that
  curve. We therefore do not report n, I₀ or R_s as results.
- **What survives is the comparison within a sweep.** Defect and background have the same ideality
  (difference ≤ 0.2 in A), so the defect does not change the shape of the curve, only its
  prefactor.
- **Tip-independent version.** In the exponential range (+0.5 … +1.2 V) the per-scan ratio obeys
  ln ρ = ln(I₀,def/I₀,bg) + (1/n_def − 1/n_bg)·qV/kT. A line fit gives the apparent barrier
  difference ΔΦ = −kT·ln ρ and the ideality difference:

  | defect | ΔΦ vs annulus | ΔΦ vs far field | Δ(1/n) vs annulus |
  |---|---|---|---|
  | A D0 | 12.7 meV (11.6–12.9) | 23.8 meV (21.8–25.1) | 0.0002 ± 0.0008 |
  | A D1 | 21.0 meV (19.7–21.3) | 29.2 meV (27.4–29.9) | 0.0015 ± 0.0010 |
  | B | 12.1 meV (10.4–14.0) | – | −0.0115 ± 0.0007 |

  In brackets: range over three other fit windows (the statistical error is 0.2 meV; the window
  dominates). ΔΦ scales with the assumed temperature.
- **Reading.** The defect raises the apparent barrier by 13–29 meV, about kT. With n ≈ 6–10 only
  1/n of the applied bias acts on the junction, so this small barrier appears as a bias shift of
  n·ΔΦ = 0.10–0.24 V, in agreement with the shift measured directly above. B again matches D0
  (12.1 vs 12.7 meV).
- **Limits.** n ≫ 1 means the contact is far from an ideal thermionic diode, so ΔΦ is an
  *apparent* barrier: a 40–70 % smaller effective contact area or carrier density at the defect
  would give the same ratio. Against the far field the slope is not zero (Δ(1/n) = 0.005–0.008),
  the halo and the current gradient enter there; in B the annulus partly leaves the frame.

## Checks (`checks.py`; figs/checks.png, results/checks.json)
- **Robustness of the blind detection (area A).** Detection repeated for 48 parameter sets: smoothing
  0.5 / 0.8 / 1.2 / 1.6 nm × threshold 4 / 6 / 8 / 12 robust σ × window 2 / 4 / 8 frames.
  - Peaks with no saddle between them are merged into one defect (`merge_same_blob` in `track.py`:
    the score between them stays above half the weaker peak). Without this, D0 was counted twice
    in 16 sets, from a noisy second maximum on its own halo.
  - **Exactly D0 and D1 and nothing else: 29 of 48 sets** (20 without the merge); 19 of the 24 sets
    with a threshold of 4 or 6 σ. The default (0.8 nm, 6 σ, 4 frames) is one of them and its
    results did not change.
  - D0 is found in all 48. D1, the weaker defect (1.3–2.5 times the threshold at 6 σ), is lost in 12
    of the 24 sets with a threshold of 8 or 12 σ.
  - A false peak away from both defects appears in 3 sets, all at 4 σ with the 4-frame window.
  - In 4 sets (0.5 nm smoothing with the 8-frame window) both defects are found once each, but one
    is placed more than a radius from its default position: the merge kept the maximum on the
    halo. Elsewhere positions move by at most 2.7 nm, less than one radius.
  - Subsets of the frames at the default parameters: down sweep only, up sweep only, negative bias
    only, positive bias only, first scan of each bias, |V| ≤ 1 V. All six give exactly the two
    defects.
  - Reading: the two defects do not depend on the bias range or the sweep used. The count depends
    on the threshold (D1 drops out above 6 σ, false peaks appear at 4 σ); with the finest smoothing
    the position becomes unreliable.
- **Is B's defect one of A's?** Same test as D0 vs D1, on ln ρ(V) against the annulus.
  B vs D0: correlation 0.96, scale 1.07, χ² = 48 for 30 biases (p = 0.02 for identical curves).
  B vs D1: scale 0.63, identical curves rejected (χ² = 230, p ≈ 10⁻³³), scaled p = 0.01.
  B has D0's strength at forward bias, but its excess at −2 V is smaller than either (+4 % vs +26 %
  and +10 %), and its radial profile lies between D0's and D1's (next point). B is closer to D0 than
  to D1, and not shown to be the same defect.
- **What area B misses.** Forward-bias current (+1 … +2 V) relative to the ring at 5–6 nm, the
  largest ring that fits into B: core −47 % in B (ln −0.64 ± 0.06), −29 % for D0, −61 % for D1.
  In area A that ring is itself 22 % (D0) and 18 % (D1) below the far field. If B's halo is like
  either, its core is at −57 … −59 % of the undisturbed surface, not −47 %; contrasts measured
  inside B are low by about that step at every bias where the halo is present.

- **Drift step at the pause between the two sweeps (part 4).** Between DS1 and DS2 the scan
  stopped for 1.6 min (a normal frame step is 0.3 min). The drift solution has a step of 0.63 nm
  there (0.47 nm in y, 0.41 nm in x; about 1.5 px each). It is real: three frame-to-frame matches
  span the pause (both sides are at −2 V, where the defects are visible), and the direct match of
  the two neighbouring frames gives 0.75 / 0.42 nm. The stage offsets in the file headers are
  identical, so nobody moved the sample; the drift during the pause was 0.40 nm/min against
  0.16 nm/min on average, as expected when a scanner is stopped and restarted.
  The smoothness prior runs across the pause and rounds the step a little. With the prior cut
  there (`python drift.py A cut`) the step is 0.80 nm (0.62 / 0.50); positions change by at most
  0.23 nm (the largest 1σ of the drift itself is 0.28 nm), by more than 0.1 nm in 21 of 163 frames, median
  0.03 nm, and the cross-validated error is the same (0.121 vs 0.122 nm). The default is kept.
  Area B has no step at its pause (0.11 nm, the mean drift rate).

## Transfer test on another bias-series dataset (`transfer/kpfm_test.py`; transfer/out/)
The challenge asks whether the method transfers to other bias-dependent scanning-probe data. No open
C-AFM bias series on a 2D material was found; the closest public set is a **KPFM gate-bias series**:
J. Heath et al., data for *Appl. Phys. Lett.* 129, 013101 (2026), Zenodo
[10.5281/zenodo.23608186](https://doi.org/10.5281/zenodo.23608186), CC BY-NC 4.0 (not copied into
this repo). Sample E: 40 Asylum `.ibw` maps (128 × 64 px, 6 × 3 µm) of one WSe₂ transistor, surface
potential at gate biases −2.65 … +2.75 V, bias in the same note field (`SurfaceVoltage`).
```
curl -L -o Data.zip "https://zenodo.org/records/23608186/files/Data.zip?download=1" && unzip Data.zip
python -I transfer/kpfm_test.py "<Data>/AFM files with metadata for Fig3c/SampleE" "<Data>/data used in graphs.xlsx" transfer/out
python -I transfer/kpfm_defects.py "<Data>/AFM files with metadata for Fig3c/SampleE" transfer/out
```
- **Reused:** loading by bias from the note field, alignment of all frames, per-pixel bias spectra →
  PCA → k-means (step e of `spectro.py`), signal-vs-bias curve per region.
- **Changed:** frames are registered on the height channel (phase correlation), which has features
  here; in the C-AFM data it has none. Only a retrace pass exists, so the trace/retrace z-map of
  `track.py` does not apply; the defect step is adapted in `kpfm_defects.py` (below).
- **Alignment:** drift 185 nm (y) × 202 nm (x) over the series, in three jumps between scan
  sessions; correlation of the height with the median image rises from 0.85 to 0.94.
- **Regions vs the authors' values** (their sheet lists the potential of WSe₂, graphene contact and
  gate per file; 40 files matched by number). Two principal components hold 95 %. The silhouette
  picks k = 2 (gate-coupled vs screened area), which does not separate WSe₂ from graphene. From
  k = 5 each of the three regions has its own class:

  | region | rms difference | range of the reference | dV/dV_gate, class vs authors |
  |---|---|---|---|
  | WSe₂ | 0.07 V | 0.85 V | 0.17 vs 0.17 |
  | graphene | 0.03 V | 0.31 V | −0.01 vs −0.01 |
  | gate | 0.14 V | 5.3 V | 0.91 vs 0.96 |

  k = 5 and the class-to-region assignment were chosen with the reference in hand, so this is a
  consistency check, not a blind result. The bias in the file notes differs from the listed gate
  bias by up to 0.4 V in the second block of files (the authors apply a shift there).

### Defect pipeline on the KPFM series (`transfer/kpfm_defects.py`; transfer/out/kpfm_defects_E.*)
Sample E has round local spots (~0.2 µm) in the surface potential whose contrast changes with the gate.
- **Reused from `track.py` unchanged:** sliding gate-window score (max of mean |z| over 4-frame
  windows), threshold median + 6 robust σ, saddle merge, persistence (≥ 2 windows) and compactness
  (aspect ≤ 2.5), half-width radius, per-frame visibility z with the *hidden* flag (|z| < 3),
  local refinement with the *untracked* flag (> r/2 off the drift prediction), disk vs annulus,
  error = max(scan-to-scan SEM, spatial null / √n).
- **Changed for KPFM:** one pass only, so z is in units of the frame's own robust spread; the large
  region steps (WSe₂ / graphene / gate area) are removed with a 9 px median filter before smoothing
  and the annulus background is a median; spatial-null spots avoid region edges; the contrast is
  ΔV = V_spot − V_bg in volts (a relative contrast has no meaning for a potential, whose zero is
  arbitrary). Spots whose annulus is more than half edge pixels are flagged *on region edge*: their ΔV
  mixes two regions.
- **Result:** 19 peaks → 18 after merging → **13 spots** (5 rejected as streaks or one-window
  peaks); 4 on region edges. Refinement stays ≤ 1.1 px (limit 1.5 px), so no spot is untracked;
  every spot is *hidden* in 12–20 of 34 gate values, most often near −1 V where its potential
  crosses that of its surroundings.
- **Independent check with the height** (not used for detection; spread of the same band-pass
  height statistic over the field 0.42 nm): the four spots on the WSe₂ area (D8, D9, D11, D12;
  background slope 0.12–0.27, authors 0.17) are bumps of +4.7…+7.2 nm (11–17σ), and their potential
  barely follows the gate (spot slope −0.05…+0.12): ΔV/ΔV_gate = −0.15…−0.18 ± 0.02. The spots on the gate area
  follow it less than their surroundings (−0.16 … −0.35), the two on graphene more (+0.10, +0.13),
  with height dips of ~1 nm. Slope errors are scaled by the scatter, which is dominated by the
  session offsets that shift all spots together (gate > 1.9 V).
- **Limits:** spot radius is 2 px (94 nm), so the contrast is averaged over few pixels; no ground
  truth for the spots; what the bumps are (bubbles, residue) is not established here.

### More public KPFM data (`transfer/kpfm_more.py`; transfer/out/kpfm_defects_{A,B,C,photo,dev_*}.*)
Same code and parameters (length scales in nm, converted per dataset); frames that are not square
in nm per pixel are block-averaged. Without a height channel the frames are registered on the
gradient of the potential, and a frame whose shift exceeds 20 % of the frame is dropped (one D2 map).
```
# Heath et al., same record, Fig. 3b samples A, B, C
python -I transfer/kpfm_defects.py "<Data>/AFM files with metadata for Fig3b/SampleB" transfer/out B
# Zenodo 15235592 (CC BY 4.0): Bruker .spm photo-KPFM series; Zenodo 23797502 (CC BY 4.0): MoS2 device maps
python -I transfer/kpfm_more.py <15235592>/raw_data_fig02b/raw_data_fig02b <23797502> transfer/out
```
| data | frames, pixel | result |
|---|---|---|
| Heath A (WSe₂ FET, gate series) | 28, 7.8 nm | 0 peaks above threshold: no spots |
| Heath B | 15 usable (others lack a channel or have another size), 23 nm | 2 spots: one on a region edge, one (B-D1) with ΔV −0.13 → +0.10 V over the gate, resolved in 5 of 15 |
| Heath C | 19 → 32 × 32 px, 62 nm | 2 spots, both height bumps (+2.6, +1.5 nm), resolved 14/16 and 12/16; C-D0 ΔV +0.23 V at −2 V, ≈ 0 at −0.5 V, +0.47 V at +0.2 V (same V-shape as the Fig. 3b curves) |
| [15235592](https://doi.org/10.5281/zenodo.15235592), photoelectrode, dark–light–dark, 21 frames of 128 × 512 | 21, 9.8 nm | 0 spots (2 frame-edge streaks rejected). The light shift is global: 5th-percentile potential −0.24 V (dark) → −0.65 V (light) → −0.31 V, the same course as the authors' four ROIs (−0.20…−0.23 → −0.55…−0.63 V), which checks the loader and scale |
| [23797502](https://doi.org/10.5281/zenodo.23797502), MoS₂ devices O1 / D1 / D2, 50 µm maps | 8–10, 98 nm, 3 biases | 17 / 258 / 10 spots, mostly in grainy flake areas and at electrode edges |

- **Repeat test on the device maps.** Each has ≥ 4 maps at 0 V. A spot that is real keeps the sign
  of its z in all of them (chance 0.125): O1 0.29, D2 0.20, D1 0.63. Visible (|z| ≥ 3) in all 0 V
  maps: 0, 2 and 58 spots. So O1 and D2 are noise-level detections. D1 has reproducible structure,
  but it is a 1–3 px granular texture over the flake with |ΔV| ≈ 0.02 V, not isolated defects. At
  98 nm pixels and 3 bias values the score threshold (median + 6σ of a few frames) is too low; a
  minimum frame count or a split-half test would be needed before calling spots here.
- **Not used:** Zenodo 17474142 (MoS₂ nanotubes, Omicron `.mtrx`) has only 3 single Kelvin frames
  (initial / injection / next day); 19588748 and 24541499 (~2 GB each) were not downloaded.
- **Caveat:** C's height statistic has a robust σ of 0.03 nm because most of the field is flat
  and identical; σ-multiples of its bumps are therefore not quoted.

## Test against ground truth: simulated series (`synth.py`; figs/synth.png, results/synth.json)
The real data have no ground truth, so every check above is internal consistency. `synth.py` renders
a bias series in the format of area A (164 frames, 256², 86 nm, two sweeps with a pause) in which
everything is known, runs `drift.py`, `track.py`, `spectro.py` and `window_search.py` on it **with their default
parameters**, and scores the output. Five independent series (seeds 0–4).

The figure on the front page shows the first of the five series (top and middle row: the unchanged
workflow; bottom row: the three fixes described at the end of this section).

**Model.** I = offset + gain · I_bg(V) · exp(Σ A_k(V) g_k) + noise, with g_k a Gaussian of given half
width and A_k(V) the peak ln ρ of defect k. Gain = frame gain × line gain (correlated along the slow
axis, partly shared by trace and retrace) × a static sample texture × a 3 % plane. Pixel noise, line
noise and texture (1.5 % rms at reverse, 3.5 % at forward bias) are set to the levels measured in
area A; drift = linear + random walk (0.06 nm per frame) + a step at the pause. The five planted
defects are not fitted to anything: T1 like the real ones (suppressed forward, onset below −1.7 V),
T2 enhanced at both polarities, T3 small and forward only, T4 a true in-gap peak (+30 % at −0.5 V,
nothing elsewhere), T5 faint (−5 %, forward only).

| | result over the five series |
|---|---|
| Detection | T1, T2, T3 found in 5 of 5 series; no false detection; position error 0.02–0.35 nm; radius 1.7–3.0 nm for true half widths 1.5–3.0 nm |
| Missed by the default detection | T4 and T5 in 5 of 5 series: score 10–14 (T4) and 12–29 (T5) against a threshold of 38–48 |
| Ratio curves | rms error in ln ρ 0.016–0.026 against the true disk/annulus value; sign right at 405 of 414 bias points with true contrast above 5 %, wrong sign at none (9 not significant) |
| Amplitude | the disk/annulus ratio returns 0.54–0.66 of the peak ln ρ, as it must for a smooth profile (the ideal value is 0.55–0.66) |
| Error bars | too small: rms pull 1.0–3.6 (median 1.8). At biases with no true contrast, 22 of 140 points come out "significant" at 2 σ (5 % expected), with \|ln ρ\| up to 0.04 |
| Drift | true span 1–11 nm; rms error 0.27–0.56 nm. Frames with a match: 0.10–0.21 nm. Frames without (91–96 of 164): 0.33–0.75 nm against an estimated 0.08–0.60 nm; error/estimate rms 1.0–3.9 |

The three weaknesses were then addressed, each fix checked on the same five series and applied
to the real data. The default detection and all earlier numbers are unchanged; only the drift
error grew (0.23 → 0.28 nm).

| weakness | fix | on the simulated series | on the real data |
|---|---|---|---|
| A defect that shows only at reverse bias is missed: the threshold on the maximum over bias is set by forward-bias texture, where currents are 100 times larger | `window_search.py`: every bias window is normalised by its own spread, a candidate needs ≥ 6 σ in ≥ 3 windows | T1–T4 found in 5 of 5 series, T4 at −0.7 … −0.3 V (true peak −0.5 V), no false candidate; T5 (−5 %) still missed | area A: only D0 and D1, **no further candidate**. Area B: not applicable (one defect fills the field) |
| Error bars of ln ρ too small: the bootstrap over scans cannot see static texture under disk and annulus | `spectro.py`, `texture_null`: the same disk/annulus at 80 defect-free positions; the static part of the spread is added in quadrature (`ln_rho_total_err`) | rms pull 1.0–3.6 (median 1.8) → 0.9–2.6 (median 1.3); false "significant" points 22 → 13 of 140; 404 of 414 true contrasts kept | area A: texture term ≤ 0.003 at reverse and ≤ 0.04 at forward bias; all excess and suppressed ranges unchanged |
| Drift error too small in feature-less stretches | `drift.py`, `gap_sigma`: a block as long as each feature-less stretch is cut out of matched frames and predicted; the held-out error is added in quadrature | error / estimate in feature-less frames 1.0–3.1 → 0.8–1.3 | area A: held-out error 0.12–0.14 nm for the four stretches (8–26 frames), 1σ max 0.23 → 0.28 nm; area B has no such stretch |

What remains after the fixes:
- **No reverse-bias-only defect in area A at the 6 σ level.** A +30 % in-gap peak of 2 nm half
  width at −0.5 V would have been found. Weaker or smaller ones are not excluded.
- **The real texture is smaller than the simulated one at the scale of a defect**: ≤ 0.3 % in
  ln ρ at reverse bias against up to 4 % in the simulation. The excess of D0 and D1 below −1.7 V
  stands with the full error. For area B the texture term cannot be measured in its own field;
  with area A's value its excess at −2.0 V (ln ρ = +0.040 ± 0.008) stands, but that is a transfer
  from another field, not a measurement.
- The remaining excess of pulls (median 1.3) comes from errors shared between neighbouring biases:
  the texture under one defect is the same at every bias, so misses come in runs.
- A step at a pause that falls inside a feature-less stretch cannot be seen at all (one of the
  five series; there the drift error was 0.46 nm). In the real area A three matches span the pause.
- The published contrasts are disk/annulus values and understate the peak value by about a third.

Not modelled: distortion within a frame, tip changes that alter the shape of a defect, the 10 nm
field of area B (where one defect fills the frame and another branch of `track.py` runs), and the
halo. The defects that are found are found because they are strong; the test says nothing about
real defects of unknown shape.

## Open
- **Peak or onset below −1.7 V: mostly answered (Dec 22, `reverse_edge.py`; figs/reverse_edge.png).**
  ln ρ (`checks.py`, part 5) could not decide it, partly because it is diluted by the position-independent
  plateau current. Regressing I_def on I_bg scan by scan (−1.5 … −2.0 V, free offset per sweep)
  removes the plateau without having to know it:

  | defect (annulus) | factor k, first sweep | second sweep | curvature z, both sweeps |
  |---|---|---|---|
  | A D0 | 1.55 ± 0.06 | 1.59 ± 0.04 | +0.7 |
  | A D1 | 1.21 ± 0.05 | 1.26 ± 0.04 | +1.6 |
  | B D0 | 1.16 ± 0.03 | 1.24 ± 0.04 | −1.1 |

  - **A constant factor describes the excess**: the defect multiplies the local reverse turn-on; an
    onset of its own is not needed. At 160 defect-free disks k = 1.00 ± 0.03 and 95 % have |z| < 1.7.
  - **No dI/dV peak inside the sweep in area A**: the excess current grows fastest in the last
    0.1 V step, in both sweeps and for both defects. In B one sweep of two shows a drop (−1.8 pA).
  - **Power** (injected into D0): an own onset at −1.85 V or beyond is found in ≥ 94 % of the
    trials, one at −1.75 V in 14 %; a peak of the factor k (σ 0.1 V) at −1.8 V in 99 %, at −1.7 V
    in 61 %, at −1.9 V in 1 % (blind spot).
  - **Against it:** the first sweep of A alone has positive curvature (t = +2.4 and +2.3, 9 dof),
    not reproduced in the second; with the far-field background it is stronger (z = +2.8 and +2.1
    combined), but there is no null test for that background.
  - Consequence: the excess is not evidence for a defect level. A bias shift of the turn-on by
    0.05–0.07 V (D0) gives the same factor, and has the sign of the forward shift (reverse
    earlier, forward later), as for a negatively charged defect. Interpretation, not shown.
  - **Still open: a level beyond −2.0 V.** Needs data. Files MoS2_0188–0480 of the same session,
    recorded between the shared areas A and B, are not in the public set; ask whether they hold
    lower biases. Otherwise a sweep to −2.5 V in 0.05 V steps (extrapolated 0.5–9 nA at the
    defect), with −1.5 V scans in between to monitor the tip: the current at −2.0 V rose by a
    third between the two sweeps of A.
