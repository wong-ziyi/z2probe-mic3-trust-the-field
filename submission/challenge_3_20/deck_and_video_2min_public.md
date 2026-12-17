# Challenge 3.20: 7-Slide Walkthrough & 2-Minute Dynamic Video Script

- **Event:** Machine Learning for Microscopy Hackathon 3 (MLM3) · Challenge 3.20 (Trust the Field)
- **Team & Authors:** Team Z² Probe — Kun Zhao (Team Leader; Department of Oral Rehabilitation and Regenerative Medicine) and Ziyi Wang (Department of Advanced International and Information Dentistry), Graduate School of Medicine, Dentistry and Pharmaceutical Sciences, Okayama University, Japan
- **Title:** Shot-Noise Identifiability, Resolution Traps, and Failure-Aware Sequential Stopping in Off-Axis Electron Holography
- **Resources:** Code: `https://github.com/wong-ziyi/z2probe-mic3-trust-the-field` · Online Dashboard: `https://www.wong-ziyi.com/z2probe-mic3-trust-the-field/` · Video (YouTube): `https://youtu.be/Is_wS5K6KFw` · Release Mirror: `https://github.com/wong-ziyi/z2probe-mic3-trust-the-field/releases/tag/v1.0.5`
- **Target Duration:** `110–118 s` (`< 120 s`, `~220–245` spoken words at natural `~2.1 words/sec` pace).
- **Format:** `1920 × 1080`, `30 fps`, `-16 LUFS` narration with synchronized wrapped captions (`<= 2` lines/cue, zero visual overlap).
- **How this video extends beyond the 2-page PDF:** Animates physical mechanisms compressed into static tables in the 2-page report: live complex wave accumulation vs. per-pair branch-cut explosion, the independent-pixel shot-noise reference (0.0477 rad / ~41 pairs on 43 × 32 boxes vs. observed 0.0450 rad at 5 electrons/px and 16 pairs), Wiener's -56.8% MTF bandwidth collapse, animated failure catches on real Gatan K2 Vacuum, GaAs, Magnetite, and YIG datasets, how our unified framework advances beyond prior studies, and a live ~5-second CPU replay walkthrough.

---

## Slide-by-Slide Plan (Extended Visual Content Beyond 2-Page PDF)

| Slide | Target Window | Dynamic Visual / Extended Content Beyond 2-Page PDF | Role in Single Storyline |
| :---: | :---: | --- | --- |
| **1** | `0:00–0:15` | Live Animation (`hero_sequential_stopping.gif`): Real-time complex wave accumulation, confidence interval tightening, and approximate shot-noise reference curve | Central physical question & low-dose identifiability ceiling |
| **2** | `0:15–0:33` | Live Animation (`unwrap_vs_complex.gif`): Low-dose per-pair unwrap branch-cut explosion vs. coherent complex averaging & signed cross-pair power at fixed radius-8 resolution | Why complex-domain accumulation & signed power work |
| **3** | `0:33–0:51` | Off-sideband noise PSD propagation + jackknife overdispersion ratio + O'Brien–Fleming vs. normal-mixture stopping boundaries | Calibrated uncertainty & drift diagnostics |
| **4** | `0:51–1:09` | Unseen 200-scene stress Pareto chart (valid-140 MAE 0.0224 vs. 0.0345 rad; accepted MAE 0.0087 vs. 0.6009 rad across 69 vs. 79 accepts; 0.00835 vs. 0.00847 rad on 58 shared accepts; 60/60 vs. 42/60 refusals; 3/200 wrap-only wrong vs. 13/200 starter) + Wiener -56.8% MTF collapse | Quantitative H1 vs. H2 strong-inference findings |
| **5** | `1:09–1:27` | Live Animation (`failure_atlas_real_k2.gif`): 60-row overflow readout band, raw vs. Hann Vacuum PSD (95.9% to 11.3%), GaAs 10-residue invalid catch, Magnetite -5.78 mrad/nm ramp removal & YIG 8/8 missing-reference refusal | Real direct-detector K2 failure atlas & physical scope |
| **6** | `1:27–1:42` | Comparison with prior holography studies (1948–2026) → our unified contribution & 4-step trustworthy operating rule | Scientific originality, domain positioning & practical takeaway |
| **7** | `1:42–1:56` | Live Animation (`replay_dashboard_demo.gif`): `~5 s` CPU `make replay` (all 7 strategies + real-data CLI), archived-scalar `make verify-stats`, zero model weights, and online dashboard | Practical reproducibility & open deployment |

---

## Spoken Narration Script (`~228` words, target `110–118 s`)

### Slide 1 (`0:00–0:15`)
> "In off-axis electron holography, smooth phase maps often hide severe bias. When can an automated microscope trust a weak phase measurement, acquire more frames, or call the scan invalid?"

### Slide 2 (`0:15–0:33`)
> "Unwrapping low-dose pairs individually triggers two-pi branch cuts, while magnitude averaging adds false visibility at zero signal. Accumulating linear sideband waves in complex space lifts signal-to-noise before unwrapping at fixed radius-eight resolution."

### Slide 3 (`0:33–0:51`)
> "Fourier filtering correlates pixels, and an approximate shot-noise reference sits near zero point zero four seven seven radians at five electrons per pixel. We propagate off-sideband noise spectra, check overdispersion, and stop with O'Brien–Fleming bounds."

### Slide 4 (`0:51–1:09`)
> "On 200 stressed scenes, complex stopping cuts wrong accepts from 13 to 3, rejects all 60 failures, and holds accepted error at 8.7 mrad (0.0087 rad) while matching starter on shared accepts, as Wiener loses 56.8% bandwidth."

### Slide 5 (`1:09–1:27`)
> "Across four K2 datasets, our gates isolate a sixty-row overflow band, cut vacuum noise error from ninety-six to eleven percent using Hann windowing, flag ten gallium arsenide residues, remove Magnetite's minus five point seven eight milliradian-per-nanometer ramp, and refuse unreferenced YIG."

### Slide 6 (`1:27–1:42`)
> "Prior studies tackled noise, drift, and unwrapping separately. We unify them into four rules: benchmark against shot noise, average in complex space, audit filters for resolution loss, and refuse carrier or reference failures loudly."

### Slide 7 (`1:42–1:56`)
> "Our open code needs zero model weights, runs on CPU in about 5 seconds with make replay, supports real hologram files, verifies tables from archived scalars, and ships an online dashboard."
