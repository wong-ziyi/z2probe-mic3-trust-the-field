# Shot-Noise Identifiability, Resolution Traps, and Failure-Aware Sequential Stopping in Off-Axis Electron Holography

[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![Release: v1.0.0](https://img.shields.io/badge/release-v1.0.0-0969da)](pyproject.toml)
[![Online Dashboard](https://img.shields.io/badge/dashboard-wong--ziyi.com-0072B2)](https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/)

**Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 3.20 · Trust the Field**

**Team Z² Probe:** **Kun Zhao**¹ (Team Leader), **Ziyi Wang**²  
¹Department of Oral Rehabilitation and Regenerative Medicine · ²Department of Advanced International and Information Dentistry — Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan

[2-Page Report PDF](submission/challenge_3_20/summary_2page_public.pdf) · [Interactive Online Dashboard](https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/) · [2-Minute Video Presentation](https://github.com/wong-ziyi/z2probe-mic3-trust-the-field/releases/tag/v1.0.0) ([Script](submission/challenge_3_20/deck_and_video_2min_public.md)) · [Quick Start](#quick-start-reproduce-the-validation-replay-and-verify-all-tables-in--10-s) · [Dependencies & Data](#dependencies-input-data-and-model-weights) · [Visual Walkthrough](#visual-walkthrough) · [Main Findings](#main-findings)

---

## Core Scientific Discovery

Off-axis electron holography measures internal electrostatic potentials and projected magnetic phase gradients directly from interference fringes, yet smooth Fourier-filtered phase maps routinely mask severe failures under low electron dose, weak fringes, detector readout corruption, sub-pixel carrier shifts, or thermal specimen drift. Every sequential acquisition decision (**accept**, **acquire more**, or **invalid**) must be justified strictly from observed holograms without peeking at ground truth or sacrificing spatial resolution.

Evaluated blind across the unseen 6-scene benchmark (1/6 accepted, 0/6 wrong, tying Starter Quality Gate after a conservative overdispersion refusal on seed 10003 at 0.00297 rad error and 0.02282 rad half-width) and 200 stressed scenes (140 valid regimes plus 60 mandatory-refusal regimes; stress-suite seeds were generated automatically inside the isolated evaluator prior to evaluation) at fixed radius-8 cosine spatial resolution, coherent complex-domain sequential stopping establishes a clear low-dose identifiability ceiling (for 5 electrons/px and 0.35 visibility on the 43 × 32 = 1,376-pixel boxes, an independent-pixel shot-noise model gives 0.0477 rad at 16 pairs—about 41 pairs for 0.03 rad—closely tracking the observed 0.0450 rad half-width). Across the 200 stressed scenes (140 valid + 60 mandatory-refusal), Coherent Complex O'Brien–Fleming lowers valid-scene MAE from 0.0345 to **0.0224 rad**, achieves observed **95.0%** valid interval coverage (133/140), rejects **60/60 (100%)** mandatory failures (vs. 42/60 starter), uses fewer frames across all 200 scenes (**21.48 vs. 26.44**; **27.26 vs. 27.94** on the 140 valid scenes), and reduces wrong accepts to **3/200 (1.5%)**—all 3 in steep phase wraps (0.036–0.049 rad; 0/180 wrong outside wraps)—vs. **13/200 (6.5%)** for Starter Quality Gate (including 10 catastrophic ~4.68 rad carrier-mismatch accepts). Refusing those 10 catastrophic failures lowers accepted MAE from 0.6009 to **0.0087 rad** (**68.8×** across different acceptance sets of 69 vs. 79 scenes; on the **58 jointly accepted scenes**, MAE is nearly identical at **0.00835 vs. 0.00847 rad**, 25 wins / 0 ties / 33 losses, -15.87% mean fractional reduction), while accepting 69/140 (49.3%) valid scenes (34.5% of all 200, constrained by low-dose shot noise). All-200 diagnostic MAE (1.1399 rad, -406.54% paired; Wiener -3364.51%) includes the 60 mandatory-refusal cases (absent-fringe, drift, and carrier-shifted scenes) separately from valid-scene error. Split-half complex Wiener filtering lowers 16-pair phase RMSE by 32.34% and gradient RMSE by 42.86% across all 200 calibration scenes (48.33% phase and 61.39% gradient across the 140 valid scenes) only by collapsing 50% spatial transfer bandwidth by 56.83% (row) and 54.64% (column). Across four public Gatan K2 datasets, truth-free gates isolate a 60-row detector overflow band, expose boundary spectral leakage in raw PSD estimation (95.9% vs. 11.3% Counting error after Hann windowing), remove a -5.78 mrad/nm Magnetite carrier ramp, flag 10 unwrapping residues in GaAs, and refuse all 8 unreferenced YIG temperature stacks.

![Real-time complex wave accumulation and calibrated sequential stopping](docs/assets/hero_sequential_stopping.gif)

---

## Quick Start: Reproduce the Validation Replay and Verify All Tables in < 10 s

### 1. Offline CPU Replay, Statistical Verification, and Dashboard (MIT)

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-trust-the-field.git
cd z2probe-mic3-trust-the-field
python -m venv .venv && . .venv/bin/activate
make install
```

All verification targets run offline on plain CPU with single-thread BLAS/OpenMP pinned inside `Makefile`:

```bash
make replay         # ~4 s on plain CPU: runs coherent complex stopping vs. controls + writes summary & plots
make verify-stats   # Independently recomputes all benchmark tables at 1e-6 tolerance (mutation-tested)
make dashboard      # Builds the offline HTML summary dashboard at runs/replay/dashboard.html (git-clean)
make test           # Runs the complete MIT unit and zero-truth isolation test suite
```

### 2. Optional Real Gatan K2 Experimental Diagnostics (`CC-BY-4.0` Pinned Upstream Fetch)

All four experimental datasets (HoloDenoiser Vacuum 40 full-FOV pairs, GaAs p–n junction 30-frame stack, ER-C Magnetite 30-frame stack, and ER-C YIG 8-temperature series) remain at their 3 upstream Zenodo records (18 CC-BY-4.0 files). Run `make fetch-eval` to download and SHA-256 verify the pinned Zenodo archives for experimental inspection with `pip install -e ".[real]"`:

```bash
make fetch-eval
pip install -e ".[real]"
```

---

## Dependencies, Input Data, and Model Weights

| Component | Management & Location | Licence | Notes |
| --- | --- | --- | --- |
| **Core Python packages** | `pyproject.toml` (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `scikit-image>=0.24`, `jsonschema>=4.0`) | MIT / BSD / PSF | Installed via `make install`; optional extras: `.[test]` (`pytest`), `.[real]` (`dm4`, `tifffile`) |
| **Pretrained model weights** | **None required (0 external model weight files)** | MIT (code) | Pure analytical complex wave optics, off-sideband PSD propagation, reliability-sorted unwrapping, and split-half complex Wiener; runs 100% offline on CPU |
| **Synthetic holography engine** | Included in `src/mic_agent/` | MIT | Deterministic off-axis Poisson/readout/drift/carrier-shift simulator matching starter radius-8 cosine aperture |
| **HoloDenoiser Vacuum & GaAs** | Pinned upstream fetch (`artifacts/manifest.json`) | CC-BY-4.0 | Zenodo `doi:10.5281/zenodo.22226804` (40 full-FOV K2 Vacuum pairs + 30-frame GaAs p–n stack), never vendored |
| **ER-C Magnetite Nanocube** | Pinned upstream fetch (`artifacts/manifest.json`) | CC-BY-4.0 | Zenodo `doi:10.5281/zenodo.21108532` (30-frame minus stack + processed maps; phase/gradient scope per Vas 2025) |
| **ER-C YIG Heating Series** | Pinned upstream fetch (`artifacts/manifest.json`) | CC-BY-4.0 | Zenodo `doi:10.5281/zenodo.15222400` (8 temperature stacks, 75 frames, unreferenced heating series) |
| **Online interactive dashboard** | Committed at `docs/dashboard/index.html` → [wong-ziyi.com/z2probe-mic3-trust-the-field/](https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/) | MIT | Zero-CDN Portal (0 External Scripts) deployed via GitHub Pages (`.github/workflows/pages_dashboard.yml`) |

---

## Visual Walkthrough

| Mechanism: Complex Accumulation vs. Per-Pair Unwrapping | Real K2 Failure Atlas: Detector Band, Ramp & Residues |
| :---: | :---: |
| ![Low-dose per-pair unwrap explosion vs. coherent complex accumulation](docs/assets/unwrap_vs_complex.gif) | ![Live diagnostic catches on real K2 Vacuum, GaAs, Magnetite, and YIG holograms](docs/assets/failure_atlas_real_k2.gif) |
| *Accumulating linear complex waves before unwrapping prevents single-frame 2π branch cuts at identical radius-8 resolution.* | *Automated gates isolate the 60-row overflow readout band, remove the -5.78 mrad/nm Magnetite carrier ramp, flag GaAs residues, and refuse unreferenced YIG stacks.* |

![Offline CPU replay and interactive zero-CDN dashboard verification](docs/assets/replay_dashboard_demo.gif)
*Plain CPU `< 10 s` `make replay` workflow alongside the interactive zero-CDN online dashboard at [wong-ziyi.com/z2probe-mic3-trust-the-field/](https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/).*

---

## Main Findings

Every benchmark figure below regenerates independently from `results/per_case_metrics.json` via `make verify-stats` (`1e-6` tolerance, mutation-tested). No population superiority claims are made; all metrics are reported descriptively with exact denominators.

### 1. Unseen Synthetic Benchmark and 200-Scene Stress Suite (Fixed Radius-8 Cosine Aperture)

| Strategy | Unseen Test Accept (`n = 6`) | Unseen Test Wrong Accepts | Valid Stress Accept (`n = 140`) | Valid Stress 95% Coverage (`n = 140`) | Mandatory Refusals (`n = 60`) | Stress Wrong Accepts (`n = 200`) | Stress Mean Frames | Valid-140 / Accepted MAE (rad) | All-200 Diag MAE incl. 60 Mandatory-Refusal Cases (rad) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed-4 (starter control) | 6/6 | 4/6 | 140/140 (200/200) | 96.4% (135/140) | 0/60 | 50.0% (100/200) | 8.00 | 0.0595 / 0.6193 | 0.6193 |
| Fixed-16 (starter control) | 6/6 | 2/6 | 140/140 (200/200) | 95.7% (134/140) | 0/60 | 37.5% (75/200) | 32.00 | 0.0339 / 0.5663 | 0.5663 |
| Starter Quality Gate (Bonferroni `t`) | 1/6 | 0/6 | 61/140 (79/200) | 96.4% (135/140) | 42/60 (70.0%) | 6.5% (13/200) | 26.44 | 0.0345 / 0.6009 | 0.5841 |
| Coherent Complex + Bonferroni `t` | 1/6 | 0/6 | 62/140 (62/200) | 96.4% (135/140) | 60/60 (100%) | 1.0% (2/200) | 21.16 | 0.0225 / 0.0090 | 1.1400 |
| Coherent Complex + O'Brien–Fleming (H1 ref) | 1/6 | 0/6 | 69/140 (69/200) | 95.0% (133/140) | 60/60 (100%) | 1.5% (3/200) | 21.48 | 0.0224 / 0.0087 | 1.1399 |
| Coherent Complex + Normal-Mixture CS | 0/6 | 0/6 | 45/140 (45/200) | 98.6% (138/140) | 60/60 (100%) | 0.5% (1/200) | 22.28 | 0.0221 / 0.0076 | 1.1397 |
| Split-Half Complex Wiener (H2 descriptive) | 1/6 | 0/6 | 69/140 (69/200) | 95.0% (133/140) | 60/60 (100%) | 1.5% (3/200) | 21.48 | 0.0203 / 0.0092 | 0.9898 |

- **Resolution-vs-RMSE Trap (H2):** Split-half complex Wiener reduced 16-pair phase RMSE by 32.34% (0.8863 to 0.5997 rad) and gradient RMSE by 42.86% (0.1832 to 0.1047 rad/px) across all 200 calibration scenes (including 60 mandatory-refusal cases), and by 48.33% phase (0.0565 to 0.0292 rad) and 61.39% gradient (0.0112 to 0.0043 rad/px) across the 140 valid scenes—while collapsing paired small-signal $q_{50}$ MTF cutoffs by **-56.83% (row: 6.001 to 2.590 bins)** and **-54.64% (column: 6.002 to 2.723 bins)**—demonstrating why RMSE alone cannot validate a denoiser without MTF parity checks.

### 2. Real Direct-Detector K2 Reliability Suite (`CC-BY-4.0`, 4 Datasets)

- **Vacuum 40 Full-FOV Pairs (Counting vs. Linear Mode):** Carrier validation isolates the 60-row single-precision overflow band in Linear dose-20 exposure 0.8 s (92,448 corrupted pixels producing raw overflow FFT index `[-1919, 1]`, distinct from a measurable carrier peak), validating **40/40** carriers while handling 4,107,925 negative dark-subtracted Linear pixels. Primary unwindowed off-sideband PSD fails from boundary spectral leakage (**Counting 95.9%, Linear 54.8%** median error; slopes -0.1414, -0.1985 vs. empirical -0.4841, -0.4843), while secondary unit-RMS Hann-windowed noise PSD reduces error to **Counting 11.3%, Linear 7.8%** (slopes -0.4773, -0.4752).
- **GaAs p–n Junction (30-Frame Electrostatic Stack, 0.211 nm/px):** Sequential replay flags real phase-unwrapping discontinuities honestly (**invalid at 16 pairs due to 10 interior phase residues**; apparent half-width 0.00493 rad vs. 0.11435 rad disjoint-remainder discrepancy).
- **ER-C Magnetite Nanocube (30-Frame Stack, 1.16370 nm/downsampled column):** Sub-pixel carrier estimation detects and removes the `(+0.185, +0.486)`-bin stage-move carrier offset (`-0.006721 rad` per downsampled column, **`-5.78 mrad/nm`**) while flat-fielded unwhitened bright-field registration matches published shifts (`r = 0.919, 0.718`; whitened `-0.087`, undefined). Outputs remain strictly in calibrated phase and phase-gradient units because opposite-polarity raw stacks and thickness maps are required for Tesla-scale induction mapping (Vas et al. 2025).
- **ER-C YIG Heating Series (RT to 350 °C, 8 Stacks / 75 Frames):** **100.0% (8/8)** of temperature stacks are refused for missing vacuum reference, alongside observed 9.99-bin carrier separation and `(-12.85, -14.45)` downsampled-pixel cumulative thermal drift.

### 3. Comparison with Prior Studies & Our Contributions

Prior off-axis electron holography studies addressed correlated phase noise (`Röder et al. 2014`; `Wang et al. 2026`), low-dose denoising and sideband limits (`Luo et al. 2026`), direct-detector Counting/Linear calibration (`McMullan et al. 2013/2014`; `Chang et al. 2015`), drift alignment and reference offsets (`Tamaoka et al. 2020`; `Denneulin et al. 2025`), dual-polarity magnetic field separation (`Vas et al. 2025`), reliability-sorted unwrapping (`Herráez et al. 2002`; `Ramaiah & Gorthi 2020`), and sequential confidence bounds (`Rabanser et al. 2019`; `Howard et al. 2021`; `Ramdas et al. 2023`) **independently**, without a unified truth-free stopping gate or denoiser resolution audit. **Our contribution** integrates these mechanisms into one auditable, zero-weight MIT framework that links low-dose stopping directly to shot-noise physics, enforces a small-signal MTF parity gate against spatial blurring, and catches real direct-detector pathologies across four public Gatan K2 datasets.

---

## Licence & Attribution

All source code authored in this repository is licensed under the [MIT License](LICENSE). Experimental datasets from Zenodo (`22226804`, `21108532`, `15222400`) retain their upstream **CC-BY-4.0** licences and are fetched on demand via SHA-256 manifest rather than redistributed here.
