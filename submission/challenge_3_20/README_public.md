# Shot-Noise Identifiability, Resolution Traps, and Failure-Aware Sequential Stopping in Off-Axis Electron Holography

[![License: MIT](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![Release v1.0.5](https://img.shields.io/badge/release-v1.0.5-0b2545)](pyproject.toml)

**Team Z² Probe** · **Kun Zhao** *(Team Leader)*, **Ziyi Wang**  
*Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan*  
**Event:** Machine Learning for Microscopy Hackathon 3 (MLM3) — Challenge 3.20 (*Trust the Field*)

- **Online Interactive Dashboard:** [https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/](https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/)
- **2-Page Summary Report (PDF):** [`submission/challenge_3_20/summary_2page_public.pdf`](submission/challenge_3_20/summary_2page_public.pdf)
- **2-Minute Walkthrough Video:** [YouTube (`https://youtu.be/Is_wS5K6KFw`)](https://youtu.be/Is_wS5K6KFw) · *(Open archive mirror: [GitHub Release `v1.0.5`](https://github.com/wong-ziyi/z2probe-mic3-trust-the-field/releases/tag/v1.0.5))*

---

## Core Operational Result

When should an automated microscope stop acquiring off-axis electron holograms? We average linear complex sideband waves before phase unwrapping, compute calibrated uncertainty from off-sideband noise power spectral density (PSD) and linearized leave-one-pair-out variance, accept when the O'Brien–Fleming interval half-width falls within 0.03 rad, and explicitly flag corrupted acquisitions as invalid. Across 200 unseen stressed scenes (140 valid regimes plus 60 mandatory-refusal regimes; stress seeds were generated automatically inside the isolated evaluator prior to evaluation), Coherent Complex O'Brien–Fleming rejected **60/60 (100%)** designated failures (vs. 42/60 for Starter Quality Gate), cut wrong accepts **4.3×** from **13/200 (6.5% all; 13/79 = 16.5% accepted)** to **3/200 (1.5% all; 3/69 = 4.3% accepted)**, lowered valid-scene MAE from 0.0345 to **0.0224 rad**, and used 19% fewer frames (**21.48 vs. 26.44** across all 200 scenes; **27.26 vs. 27.94** on valid-140). On the 6-scene unseen test split (`10000..10005`), it tied Starter Quality Gate at **1/6 (0/6 wrong)** after a conservative overdispersion refusal on seed 10003 (and accepted **2/6 vs. 1/6** on the 6-scene validation split reproduced by `make replay`). Across four public CC-BY-4.0 Gatan K2 datasets, diagnostic adaptations of the same gates isolate a 60-row detector overflow band, fix raw-PSD boundary spectral leakage via Hann windowing (`95.9% → 11.3%` Counting error), catch 10 GaAs unwrapping residues, remove a `-5.78 mrad/nm` Magnetite ramp, and flag all 8 unreferenced YIG heating stacks as invalid.

![Coherent complex accumulation and sequential stopping](docs/assets/hero_sequential_stopping.gif)

---

## Quick Start: Run Synthetic Splits, Custom Real Data, and Statistical Verification

### 1. Offline CPU Evaluation, Verification, and Local Replay Dashboard

```bash
git clone https://github.com/wong-ziyi/z2probe-mic3-trust-the-field.git
cd z2probe-mic3-trust-the-field
python -m venv .venv && source .venv/bin/activate
make install

# Run all 7 strategies on the 6-scene validation split (~5 s on CPU; writes CSV, JSON, replay_history.json, overview PNG, and phase/*.npy)
make replay

# Run the unseen 6-scene test split (seeds 10000..10005) or any custom procedural seed
python scripts/evaluate_holography.py --mode synthetic --split test --arms all --out runs/test
python scripts/evaluate_holography.py --mode synthetic --seeds 42,43 --counts 40 --visibility 0.35 --out runs/custom

# Evaluate real or custom experimental holograms (.tif/.tiff, .npz, .npy; install `pip install -e ".[real]"` for .dm4)
# Single-exposure pair (explicitly reports diagnostics without sequential stopping claims; early-gate invalids omit phase .npy while terminal residue/budget refusals retain diagnostic phase .npy):
python scripts/evaluate_holography.py --mode real --object path/to/object.tif --reference path/to/reference.tif --out runs/real_pair
# Repeated matched stack (causal prefix-isolated sequential stopping) or missing reference (--reference none -> structured invalid):
python scripts/evaluate_holography.py --mode real --object path/to/stack_obj.npz --reference path/to/stack_ref.npz --out runs/real_stack
python scripts/evaluate_holography.py --mode real --object path/to/unreferenced.dm4 --reference none --out runs/real_noref  # requires .[real]

# Recompute all archived benchmark tables from per-case scalars (1e-6 tolerance, mutation-tested)
make verify-stats

# Build local offline replay dashboard at runs/replay/dashboard.html (keeps committed docs/dashboard/index.html clean)
make dashboard

# Run unit, CLI schema, real-mode, and observation-only prefix-isolation tests
make test
```

### 2. Optional Upstream Real Gatan K2 Data Fetch (CC-BY-4.0)

Raw multi-GB Gatan K2 experimental archives are never redistributed in this repository; they remain at their 3 upstream Zenodo records (18 CC-BY-4.0 files). Install the optional real-data readers (`pip install -e ".[real]"`) and fetch verified upstream files into git-ignored `artifacts/` via SHA-256 manifest:

```bash
pip install -e ".[real]"
make fetch-eval
```

---

## Dependencies, Input Data & Model Weights

| Component | Source / Specification | License | Notes |
| --- | --- | --- | --- |
| **Project source code** | `src/mic_agent/`, `scripts/`, `tests/` | MIT | Zero pretrained neural weights; analytical complex wave optics, off-sideband PSD propagation, reliability-sorted unwrapping, and split-half Wiener |
| **Core Python packages** | `pyproject.toml` (`numpy>=2.0`, `scipy>=1.13`, `matplotlib>=3.8`, `scikit-image>=0.24`, `jsonschema>=4.0`) | BSD / PSF / MIT | Installed via `make install`; optional extras: `.[test]` (`pytest`), `.[real]` (`dm4`, `tifffile`) |
| **Synthetic holography engine** | `src/mic_agent/holo_3_20_eval.py` & `scripts/evaluate_holography.py` | MIT | Includes validation (`100..105`), test (`10000..10005`), and custom procedural Poisson generators; the 200-scene stress suite is verified from archived per-case scalars (`results/per_case_metrics.json`) |
| **Gatan K2 Vacuum & GaAs** | Luo et al. (`Zenodo 22226804`) | **CC-BY-4.0** | Fetched upstream via `artifacts/manifest.json` (`make fetch-eval`) |
| **ER-C Magnetite Nanocube** | Denneulin / ER-C (`Zenodo 21108532`) | **CC-BY-4.0** | Fetched upstream via `artifacts/manifest.json`; calibrated phase & gradient scope (`Vas et al. 2025`) |
| **ER-C YIG Heating Series** | ER-C (`Zenodo 15222400`) | **CC-BY-4.0** | Fetched upstream via `artifacts/manifest.json`; unreferenced non-stationary stacks |
| **Hosted scientific dashboard** | `docs/dashboard/index.html` → [wong-ziyi.com/z2probe-mic3-trust-the-field/](https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/) | MIT | Static zero-CDN HTML portal (0 external JS/CSS scripts; archived benchmark tables + interactive shot-noise explorer), separate from local `make dashboard` replay output |

---

## Visual Walkthrough of Core Mechanisms

| Low-Dose Unwrapping vs. Coherent Complex Averaging | Real Gatan K2 Direct-Detector Failure Atlas | Offline CPU Replay & Verification |
| :---: | :---: | :---: |
| ![Unwrap vs Complex](docs/assets/unwrap_vs_complex.gif) | ![Real K2 Failure Atlas](docs/assets/failure_atlas_real_k2.gif) | ![CPU Replay Demo](docs/assets/replay_dashboard_demo.gif) |

---

## Key Quantitative Findings (`results/benchmark_summary.json`)

Core archived terminal splits (`412 × 7` scenes), `140` transfer probes, `10,000` bootstrap draws, and four K2 dataset summaries are recomputed at `10⁻⁶` absolute tolerance from `results/per_case_metrics.json` via `make verify-stats`; accepted-coverage cells across all seven strategies are verified directly against `results/per_case_metrics.json` by `make test`, and live validation replay (`2/6` vs. `1/6`) is verified by `make replay`. Neither hypothesis met every composite criterion simultaneously; all seven strategies are reported side by side against controls.

### 1. Unseen 6-Scene Benchmark & 200-Scene Stress Suite (Fixed Radius-8 Cosine Aperture)

| Strategy | Test Acc. (Wrong) | Valid Stress /140 (All/200) | Valid 95% Hits /140 | Accepted Coverage | Mand. Ref. /60 | Wrong /200 (Wrong /Acc.) | Mean Frames | Valid-140 / Acc. MAE (rad) | All-200 Diag MAE* (rad) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed-4 (control) | 6/6 (4) | 140 (200) | 135 (96.4%) | 175/200 (87.5%) | 0 | 100 (50.0% / 50.0%) | 8.00 | 0.0595 / 0.6193 | 0.6193 |
| Fixed-16 (control) | 6/6 (2) | 140 (200) | 134 (95.7%) | 174/200 (87.0%) | 0 | 75 (37.5% / 37.5%) | 32.00 | 0.0339 / 0.5663 | 0.5663 |
| Starter Quality Gate | 1/6 (0) | 61 (79) | 135 (96.4%) | 66/79 (83.5%) | 42 (70.0%) | 13 (6.5% / 16.5%) | 26.44 | 0.0345 / 0.6009 | 0.5841 |
| Coherent Complex + Bonferroni t | 1/6 (0) | 62 (62) | 135 (96.4%) | 60/62 (96.8%) | 60 (100%) | 2 (1.0% / 3.2%) | 21.16 | 0.0225 / 0.0090 | 1.1400 |
| **Coherent Complex + O'Brien–Fleming** | **1/6 (0)** | **69 (69)** | **133 (95.0%)** | **63/69 (91.3%)** | **60 (100%)** | **3 (1.5% / 4.3%)** | **21.48** | **0.0224 / 0.0087** | **1.1399** |
| Coherent Complex + Normal-Mixture CS | 0/6 (0) | 45 (45) | 138 (98.6%) | 44/45 (97.8%) | 60 (100%) | 1 (0.5% / 2.2%) | 22.28 | 0.0221 / 0.0076 | 1.1397 |
| Split-Half Complex Wiener | 1/6 (0) | 69 (69) | 133 (95.0%) | 63/69 (91.3%) | 60 (100%) | 3 (1.5% / 4.3%) | 21.48 | 0.0203 / 0.0092 | 0.9898 |

*\*All-200 Diag MAE includes the 60 mandatory-refusal scenes (paired vs. starter: `-406.54%` O'Brien–Fleming, `-3364.51%` Wiener). Mean full interval width across all 140 valid scenes: `0.1171 rad` (O'Brien–Fleming) vs. `0.1772 rad` (Starter); across accepted scenes only: `0.0446 rad` vs. `0.0451 rad`.*

- **Low-Dose Precision Reference & Acceptance Limit:** On the `43 × 32` (`1,376`-pixel) measurement boxes at `5 e⁻/px`, `0.35` visibility, and `16` pairs, an independent-pixel small-visibility shot-noise reference yields `1.96 SE = 0.0477 rad` (`~41` pairs for `0.03 rad`), closely tracking the observed `0.0450 rad` half-width and explaining why calibrated stopping accepts `69/140 (49.3%)` stressed valid scenes (`34.5%` of all `200`).
- **Catastrophic Failure Rejection vs. Matched-Scene Precision:** Starter Quality Gate accepted `79` scenes = `61` valid (including `3` wrap misses) + `8` drifting scenes + `10` catastrophic `~4.68 rad` differential carrier-shift failures (`58` valid scenes jointly accepted by both methods). Refusing those `10` carrier failures drives the `68.8×` accepted-MAE reduction (`0.0087` vs. `0.6009 rad` across `69` vs. `79` accepts); on the `58` jointly accepted scenes, both methods match in precision (`0.00835 rad` O'Brien–Fleming vs. `0.00847 rad` Starter; `25 wins, 0 ties, 33 losses`; `-15.87%` mean fractional reduction).
- **Steep-Wrap Limitation:** All `3` O'Brien–Fleming wrong accepts (`0.036–0.049 rad`; `0/180` wrong outside wraps) occurred within `8` accepted steep-wrap scenes (`3/8 = 37.5%` conditional wrong-accept rate, `4/8` coverage), identifying steep phase wraps as the primary remaining failure mode.

### 2. Resolution Audit & Four Real Gatan K2 Diagnostic Findings (Archived Scalars + `--mode real` CLI)

- **H2 Wiener Resolution-vs-Precision Trade-Off:** Split-half complex Wiener lowered 16-pair phase RMSE by **32.34%** (`0.8863 → 0.5997 rad`) and gradient RMSE by **42.86%** (`0.1832 → 0.1047 rad/px`) across all 200 calibration scenes (and **48.33%** phase `0.0565 → 0.0292 rad` / **61.39%** gradient `0.0112 → 0.0043 rad/px` across the 140 valid scenes), but collapsed paired small-signal `q50` transfer cutoffs by **56.83%** in rows (`6.001 → 2.590` bins) and **54.64%** in columns (`6.002 → 2.723` bins), far outside the `5%` parity limit.
- **Direct-Detector Vacuum Calibration (40 Pairs):** After masking a 60-row single-precision overflow band (`92,448` pixels `> 10⁶`), `40/40` pairs pass carrier validation (`4.11M` negative Linear-mode pixels); phase-spread log-log slopes match `-1/2` (`-0.4841` Counting, `-0.4843` Linear). Unwindowed annular PSD suffers boundary spectral leakage (`95.9%` Counting / `54.8%` Linear median error), whereas unit-RMS Hann-windowed off-sideband PSD restores **`11.3%` Counting and `7.8%` Linear** median error. Vacuum pairs are separate single-exposure diagnostics rather than repeated frames of one scene.
- **GaAs p–n Junction (30 Frames):** Aligned repeat checks flag **invalid at 16 pairs** due to `10` unresolved interior phase residues despite a tight apparent half-width (`0.00493 rad` vs. `0.11435 rad` disjoint-remainder discrepancy).
- **ER-C Magnetite Nanocube (30-Frame Minus Stack):** Flat-fielded unwhitened drift matches published shifts (`r = 0.919, 0.718`; whitened `-0.087`, undefined). Sub-pixel carrier refinement removes the `(+0.185, +0.486)`-bin stage-move offset (`-0.006721 rad/col` = **`-5.78 mrad/nm`**). Converting single-polarity gradients into Tesla-scale magnetic induction requires opposite-polarity stacks and 2D thickness calibration (`Vas et al. 2025`).
- **ER-C YIG Heating Series (RT to 350 °C, 8 Stacks / 75 Frames):** **8/8 (100%)** temperature stacks are explicitly flagged as invalid for missing vacuum reference alongside `9.99`-bin carrier separation and `(-12.85, -14.45)` downsampled-pixel cumulative drift.

### 3. Comparison with Prior Studies & Our Contributions

Prior off-axis electron holography studies addressed correlated phase noise (`Röder et al. 2014`; `Wang et al. 2026`), low-dose denoising and sideband limits (`Luo et al. 2026`), direct-detector Counting/Linear calibration (`McMullan et al. 2013/2014`; `Chang et al. 2015`), drift alignment and reference offsets (`Tamaoka et al. 2020`; `Denneulin et al. 2025`), dual-polarity magnetic field separation (`Vas et al. 2025`), reliability-sorted unwrapping (`Herráez et al. 2002`; `Ramaiah & Gorthi 2020`), and sequential confidence bounds (`Rabanser et al. 2019`; `Howard et al. 2021`; `Ramdas et al. 2023`) in separate pipelines. **Our contribution** integrates complex-domain uncertainty, small-signal MTF auditing, and truth-free failure gating into one zero-weight, open-source Python framework runnable across synthetic splits and real experimental holograms.

---

## License & Citation

Source code is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Okayama University`); third-party runtime packages retain their permissive BSD/PSF/MIT licenses, and upstream Gatan K2 datasets retain their CC-BY-4.0 licenses on Zenodo. If you build on this toolkit, please cite Team Z² Probe (MLM3 Challenge 3.20, 2026) alongside the upstream Zenodo authors (`Luo et al. 2026`, `Denneulin et al. 2025`, `Vas et al. 2025`).
