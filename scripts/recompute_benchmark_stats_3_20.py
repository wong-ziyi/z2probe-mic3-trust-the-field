#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recompute holography tables from archived scalar observations only.

Read results/per_case_metrics.json and results/benchmark_summary.json
or select a directory with --public-dir. Recalculate the split metrics,
paired comparisons, resolution tests and experimental summaries.
Raw maps, registrations and peak locations are measurements. Their digests
are checked, but they cannot be reconstructed from scalar records alone.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERDICT_SHA = "8bf79202c5b88932f7498aee4db63ac2fef50845e3f5376f378c771815b34f51"
PUBLIC_DISCLOSURE = ("Automated evaluator-isolated stress seed salt provisioned before code "
                     "freeze — not human-adversarial")
ATOL = 1e-6
BASE, RAW, WIENER = "starter_quality_gate", "complex_psd_obf", "complex_wiener_matched"
CONTROL = ("always_4", "always_16", BASE)
H1 = ("complex_coherent_bonf", RAW, "complex_psd_avcs")
ARMS = (*CONTROL, *H1, WIENER)
MAPS = ("phase_rmse_rad", "gradient_rmse_rad_per_pixel")
ERRORS = ("scalar_error_rad", "measurement_error_rad", *MAPS, "total_frames", "half_width_rad")
REGIMES = ("dose", "weak", "high_contrast", "boundary", "linear", "wrap", "common_shift",
           "absent", "drift", "differential_shift")
LEVELS = (1, 2, 5, 10, 20, 50, 75, 100, 15, 30)
SPLITS = {"validation": (100, 6), "dev_stress": (2000, 200),
          "test": (10000, 6), "stress_holdout": (3000, 200)}


class Mismatch(ValueError):
    """Evidence disagrees with the recorded study."""


def require(ok, where):
    if not ok:
        raise Mismatch(where)


def compare(actual, expected, where):
    """Absolute tolerance for real numbers. Integer counts, Booleans and nulls are exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), where + " fields")
        for k, value in expected.items():
            compare(actual[k], value, f"{where}.{k}")
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, list) and len(actual) == len(expected), where + " length")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{where}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        require(type(actual) in (int, float) and math.isfinite(actual) and abs(actual-expected) <= ATOL,
                where + " numeric difference")
    else:
        require(type(actual) is type(expected) and actual == expected, where + " mismatch")


def fields(actual, where, **expected):
    for k, value in expected.items():
        require(k in actual, f"{where}.{k} missing")
        compare(actual[k], value, f"{where}.{k}")


def parse(blob):
    def unique(pairs):
        obj = dict(pairs)
        require(len(pairs) == len(obj), "duplicate JSON key")
        return obj

    def number(token):
        value = float(token)
        require(math.isfinite(value), "nonfinite JSON number")
        return value
    return json.loads(blob, object_pairs_hook=unique, parse_constant=number, parse_float=number)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check_terminal(row, arm, name, index):
    start, size = SPLITS[name]
    stratum = index % 10 if size == 200 else None
    kind = REGIMES[stratum] if stratum is not None else name
    key = f"{name}.{index}.{arm}"
    fields(row, key, policy=arm, seed=start+index, stratum=stratum, regime=kind)
    accept = row["decision"] == "accept"
    require(accept or row["decision"] == "invalid", key + " unresolved")
    require(all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] >= 0
                for k in ERRORS), key + " error or cost")
    require(type(row["total_frames"]) is int and row["total_frames"] in (8, 16, 32), key+" frames")
    if arm in CONTROL[:2]:
        fields(row, key, decision="accept", total_frames=8 if arm == CONTROL[0] else 32)
    error = row["scalar_error_rad"]
    fields(row, key, interval_covers_truth=error <= row["half_width_rad"])
    fields(row, key, wrong_accept=accept and error > .03)


def paired(left, right, metric):
    require([x["seed"] for x in left] == [x["seed"] for x in right], "paired order")
    delta = {str(x["seed"]): x[metric]-y[metric] for x, y in zip(left, right)}
    n = len(delta)
    require(n == len(left), "duplicate paired unit")
    ratios = [delta[str(x["seed"])]/x[metric] for x in left if x[metric] != 0]
    return dict(n=n, delta_by_seed=delta, wins=sum(d > 0 for d in delta.values()),
                losses=sum(d < 0 for d in delta.values()), ties=sum(d == 0 for d in delta.values()),
                baseline_mean=fmean(x[metric] for x in left) if n else None,
                arm_mean=fmean(x[metric] for x in right) if n else None,
                mean_delta=fmean(delta.values()) if n else None, zero_denominators=n-len(ratios),
                mean_fractional_reduction=fmean(ratios) if ratios else None)


def population(rows):
    chosen = [x for x in rows if x["decision"] == "accept"]
    n, a = len(rows), len(chosen)
    w = sum(x["wrong_accept"] for x in rows)
    hits = sum(x["interval_covers_truth"] for x in rows)

    def avg(key, selected=rows):
        return fmean(x[key] for x in selected) if selected else None

    result = dict(n=n, accepted=a, accepted_coverage=a/n, correct_accepts=a-w,
                  wrong=w, wrong_accept_fraction_all=w/n, wrong_accept_fraction_accepted=w/a if a else None,
                  interval_hits=hits, interval_coverage_all=hits/n,
                  interval_coverage_accepted=avg("interval_covers_truth", chosen),
                  mean_total_frames=avg("total_frames"), mean_width_rad=2*avg("half_width_rad"),
                  accepted_measurement_mae_rad=avg("measurement_error_rad", chosen),
                  accepted_scalar_mae_rad=avg("scalar_error_rad", chosen),
                  scalar_mae_all_rad=avg("scalar_error_rad"), reasons=dict(Counter(x["reason"] for x in rows)),
                  **{k: avg(k) for k in MAPS})
    if not w:
        result["zero_wrong_upper_95_all"] = 1-math.exp(math.log(.05)/n)
        result["zero_wrong_upper_95_accepted"] = 1-math.exp(math.log(.05)/a) if a else None
    return result


def split(units, name):
    require(len(units) == SPLITS[name][1], name+" size")
    for index, unit in enumerate(units):
        require(set(unit) == set(ARMS), name+" arm set")
        for arm in ARMS:
            check_terminal(unit[arm], arm, name, index)
    starter = [unit[BASE] for unit in units]
    stats = {}
    for arm in ARMS:
        rows = [unit[arm] for unit in units]
        pairs = {k: paired(starter, rows, k) for k in ERRORS}
        common = [u for u in units if u[BASE]["decision"] == u[arm]["decision"] == "accept"]
        pairs["accepted_intersection_scalar_error_rad"] = paired(
            [u[BASE] for u in common], [u[arm] for u in common], "scalar_error_rad")
        result = stats[arm] = dict(**population(rows), paired_vs_starter=pairs)
        if len(rows) == 6:
            continue
        by_regime = {k: [r for r in rows if r["regime"] == k] for k in REGIMES}
        valid = [r for r in rows if r["stratum"] < 7]
        count = sum(r["decision"] == "invalid" and r["stratum"] >= 7 for r in rows)
        result.update(valid=population(valid), mandatory_refusals=count, mandatory_refusal_rate=count/60,
                      by_regime={k: population(g) for k, g in by_regime.items()})
    return stats


def early(tables):
    before, stress = tables["validation"], tables["dev_stress"]
    checks = {}
    for arm in H1:
        v, s = before[arm], stress[arm]
        checks[arm] = dict(validation_accepts=v["accepted"] >= 3, validation_safe=v["wrong"] == 0,
                           stress_valid_coverage=s["valid"]["interval_hits"] >= 130,
                           stress_wrong_limit=s["wrong"] <= 10,
                           mandatory_refusals=s["mandatory_refusals"] == 60)
    eligible = [a for a in H1 if all(checks[a].values())]
    require(not eligible, "development eligibility changed")
    return dict(early_gates=checks, early_passed=bool(eligible), eligible_h1=eligible, h1_reference=RAW)


def transfer(probes):
    index = {(x["axis"], x["frequency"], x["seed"]): x for x in probes}
    require(len(index) == len(probes) == 140, "transfer design")
    result = {}
    for i, axis in enumerate(("row", "column")):
        rec = result[axis] = {}
        for arm in (RAW, WIENER):
            gains = [fmean(index[i, f, s][arm] for s in range(2000, 2100, 10)) for f in range(1, 8)]
            require(gains[0] > 0, "nonpositive transfer")
            normalized = np.array(gains)/gains[0]
            below = np.flatnonzero(normalized <= .5)
            require(below.size, "no half-response crossing")
            hi = int(below[0])
            q = np.interp(.5, [normalized[hi], normalized[hi-1]], [hi+1, hi])
            rec[arm] = dict(gains=gains, q50=float(q))
        shift = rec[WIENER]["q50"]/rec[RAW]["q50"] - 1
        rec.update(relative_shift=shift, parity=abs(shift) <= .05)
    return result


def maps(fixed):
    require(len(fixed) == 200, "fixed map count")
    for i, item in enumerate(fixed):
        fields(item, "fixed comparison", seed=2000+i, stratum=i%10, regime=REGIMES[i%10],
               level=LEVELS[i//10 % 10])
        for a in (RAW, WIENER):
            fields(item[a], "fixed budget", object_frames=16)
    groups = {"all": fixed, "low_dose": [x for x in fixed if x["level"] <= 5]}
    samples = np.random.default_rng(320).integers(0, 200, size=(10000, 200))
    stats = {}
    for metric in MAPS:
        parts = stats[metric] = {}
        for label, group in groups.items():
            def series(arm):
                return [{"seed": x["seed"], metric: x[arm][metric]} for x in group]
            parts[label] = paired(series(RAW), series(WIENER), metric)
        changes = np.array(list(parts["all"]["delta_by_seed"].values()))
        parts["lower_0_0125"] = float(np.percentile(np.mean(changes[samples], axis=1), 1.25))
    return stats


def retained(table):
    a, b = table[RAW], table[WIENER]
    out = dict(accepts=b["accepted"] >= a["accepted"] > 0)
    for k in ("interval_coverage_all", "interval_coverage_accepted",
              "wrong_accept_fraction_all", "wrong_accept_fraction_accepted"):
        out[k] = (None not in (a[k], b[k]) and
                  (a[k] <= b[k] if k.startswith("interval") else a[k] >= b[k]))
    return out


def ablation(fixed, probes, tables):
    axes, errors = transfer(probes), maps(fixed)
    gates = {"mtf_"+k: v["parity"] for k, v in axes.items()}
    for k in reversed(MAPS):
        rec = errors[k]
        gates[k+"_improvement"] = min(rec["all"]["mean_delta"], rec["lower_0_0125"]) > 0
        gates[k+"_low_dose"] = rec["low_dose"]["mean_delta"] > 0
    for split_name in ("validation", "dev_stress"):
        group = tables[split_name]
        for key, ok in retained(group).items():
            gates[split_name+"_"+key] = ok
        gates[split_name+"_zero_wrong"] = group[WIENER]["wrong"] == 0
    v, s = tables["validation"][WIENER], tables["dev_stress"][WIENER]
    gates.update(validation_minimum=v["accepted"] >= 3, valid_coverage=s["valid"]["interval_hits"] >= 130,
                 mandatory_refusals=s["mandatory_refusals"] == 60, stress_wrong_limit=s["wrong"] <= 10)
    success = all(gates.values())
    pc = [f"{-errors[k]['all']['mean_delta']/errors[k]['all']['baseline_mean']:+.2%}" for k in MAPS]
    summary = dict(mtf_q50_parity_str=", ".join(f"{k} {a['relative_shift']:+.2%}" for k, a in axes.items()),
                   outcome_short_summary="Wiener passed" if success else "Wiener did not qualify",
                   h2_detail_summary=f"At 16 pairs, mean phase RMSE changed by {pc[0]} and gradient "
                                     f"RMSE by {pc[1]} across 200 development scenes.")
    return dict(arm=WIENER, reference=RAW, map_stats=errors, transfer=axes, promotion_gates=gates,
                promotion_passed=success, decision="GO" if success else "NO-GO",
                failed_checks=[k for k, passed in gates.items() if not passed], **summary)


def shot_noise():
    """Illustrative independent-pixel, small-visibility calculation for the two boxes."""
    pixels = (2*128//3-128//3) * (3*128//8-128//8)
    se = math.sqrt(8/(16*5*pixels*.35**2))
    half = 1.96*se
    return dict(rectangle_pixels=pixels, seed101_A5_V035_n16_se_rad=se,
                seed101_A5_V035_n16_oracle_hw95_rad=half,
                seed101_required_pairs_for_0p03rad=math.ceil(16*(half/.03)**2))


def vacuum_stats(vac):
    pairs = vac["pairs"]
    require(len({(p["group"], p["exposure_s"]) for p in pairs}) == len(pairs) == 40, "vacuum census")
    modes = ("Counting", "Linear")
    for pair in pairs:
        fields(pair, "exposure", nominal_dose=pair["exposure_s"]*int(pair["group"].split("dose")[1]))
        for r in (pair["clean"], pair["extracted"]):
            if r is None:
                continue
            separation = math.dist(*r["peaks"])
            valid = (separation <= .65 and min(r["peak_ratios"]) >= 8 and
                     all(math.hypot(*p) > 16 and max(map(abs, p)) < 248 for p in r["peaks"]))
            fields(r, "vacuum crop", difference_bins=separation, carrier_valid=valid,
                   signed_relative_error=r["psd_prediction_rad"]/r["phase_std_rad"]-1)
        a, b = pair["object"], pair["reference"]
        fields(pair, "vacuum lock", lock=a["geometry"] and b["geometry"] and pair["clean"]["carrier_valid"]
               and math.dist(a["recovered"], b["recovered"]) <= 1)
    by_mode = {}
    for name in (*modes, *sorted({p["group"] for p in pairs})):
        group = [p for p in pairs if p["group"].startswith(name)]
        dose = np.array([p["nominal_dose"] for p in group])
        x = np.log(dose)
        centered = x-x.mean()
        result = by_mode[name] = dict(n=len(group))
        measured = np.array([p["clean"]["phase_std_rad"] for p in group])
        for key, col in (("empirical", "phase_std_rad"), ("psd", "psd_prediction_rad"),
                         ("secondary_hann", "hann_prediction_rad")):
            values = np.array([p["clean"][col] for p in group])
            y = np.log(values)
            slope = float(centered @ (y - y.mean()) / (centered @ centered))
            result[key] = dict(slope=slope, intercept=float(y.mean()-slope*x.mean()),
                               fixed_slope_C=math.exp(np.mean(y+.5*x)),
                               deviation_from_minus_half=slope+.5)
            if key != "empirical":
                field = ("hann_" if key == "secondary_hann" else "") + "median_abs_relative_error"
                result[field] = float(np.median(abs(values-measured)/measured))
    common = [p for p in pairs if p["extracted"] is not None]
    bad = [p for p in pairs if any(p[k]["corrupt_pixels"] for k in ("object", "reference"))]
    negatives = sum(p[k]["negative_pixels"] for p in pairs for k in ("object", "reference"))
    locks = sum(p["lock"] for p in pairs)
    fields(vac, "vacuum", by_mode=by_mode, n=len(pairs), locks=locks, carrier_valid_str=f"{locks}/{len(pairs)}",
           negative_pixels=negatives, extracted_pairs=len(common), corrupt_pairs=len(bad),
           offsets=sum(any(p["delta_yx"]) for p in common),
           extracted_mean_std_rad=fmean(p["extracted"]["phase_std_rad"] for p in common),
           clean_matched_mean_std_rad=fmean(p["clean"]["phase_std_rad"] for p in common))
    require(len(bad) == 1, "readout band count")
    fields(bad[0], "affected pair", group="Linear-dose20", exposure_s=.8)
    damaged = bad[0]["object"]
    fields(damaged, "readout band", flagged_rows=list(range(2883, 2943)), recovered=[-549, 98])
    fields(damaged["overflow_diagnostic"], "overflow", finite_mean=False, spectrum_finite=False,
           float32_peak=[-1919, 1])

    def errors(k):
        return ", ".join(f"{m} {by_mode[m][k]:.1%}" for m in modes)

    raw = errors("median_abs_relative_error")
    fields(vac, "vacuum display", psd_scaling_error_pct_str=raw)
    return dict(carrier_valid_str=f"{locks}/{len(pairs)}", raw_psd_median_error_pct_str=raw,
                hann_psd_median_error_pct_str=errors("hann_median_abs_relative_error"))


def gaas_stats(gaas, boundaries):
    require(len(gaas["curve"]) == 15 and len(gaas["comparisons"]) == 3, "junction looks")
    selected = None
    for n, point in enumerate(gaas["curve"], 2):
        width = point["se_rad"]*math.sqrt((1+4/n)*math.log((1+n/4)*400))
        fields(point, "junction curve", pairs=n, mixture_half_width_rad=width)
        if n not in (4, 8, 16):
            continue
        i = (4, 8, 16).index(n)
        half = boundaries[i]*point["se_rad"]
        reason = "phase_residues" if point["residues"] else "precision" if half > .03 else "width_threshold"
        decision = "accept" if reason == "width_threshold" else "invalid" if n == 16 else "acquire_more"
        fields(point, "junction action", obf_half_width_rad=half, reason=reason, decision=decision)
        if selected is None and decision != "acquire_more":
            selected = (n, decision, reason)
        c = gaas["comparisons"][i]
        fields(c["disjoint"], "disjoint remaining frames", pairs=30-n)
        mu, author = point["estimate_rad"], gaas["author_overlapping_rad"]
        gap = abs(mu-c["disjoint"]["estimate_rad"])
        fields(c, "junction difference", pairs=n, abs_disjoint_rad=gap, disjoint_in_interval=gap <= half,
               abs_author_rad=abs(mu-author), abs_conjugate_author_rad=abs(mu+author))
    n, decision, reason = selected
    text = f"{decision} at {n} pairs ({reason})"
    fields(gaas, "junction stop", replay_summary_str=text, frames=30, stop_pairs=n,
           decision=decision, reason=reason)
    return dict(replay_summary_str=text)


def magnetite_stats(mag):
    a, b, offset = (np.array(mag[k]) for k in ("shifts", "published", "carrier_delta_by_pair"))
    require(a.shape == b.shape == offset.shape == (30, 2), "magnetite array size")
    da, db = a-a.mean(axis=0), b-b.mean(axis=0)
    corr = (da*db).sum(axis=0) / (np.linalg.norm(da, axis=0)*np.linalg.norm(db, axis=0))
    pitch = 3710*mag["native_nm_per_px"]/463
    change = mag["frame0_difference_rad_cache_px"]
    ramp = change*1000/pitch
    text = f"Drift r = {corr[0]:.3f}, {corr[1]:.3f}. Carrier ramp {ramp:.2f} mrad/nm."
    fields(mag, "magnetite", frames=len(a), carrier_delta_ref_minus_obj_yx=offset.mean(axis=0).tolist(),
           pearson_yx=corr.tolist(), mae_yx=abs(a-b).mean(axis=0).tolist(), cache_nm_per_column=pitch,
           frame0_difference_mrad_nm=ramp, frame0_difference_rad_native_px=change*463/3710,
           frame0_predicted_rad_cache_px=-2*math.pi*offset[0, 1]/463, summary_str=text)
    for span, value in zip(mag["whitened_span_yx"], mag["phase_whitened_yx"], strict=True):
        require((span == 0) == (value is None), "undefined correlation")
    return dict(summary_str=text)


def yig_stats(yig):
    temps = yig["per_temp"]
    require(len(temps) == len({x["label"] for x in temps}) == 8, "YIG temperatures")
    refused = 0
    for entry in temps:
        fields(entry, "YIG", reference_present=False, reason="non_stationary_or_unreferenced")
        refused += entry["decision"] == "invalid"
    span = max(math.dist(a["carrier_yx"], b["carrier_yx"]) for a in temps for b in temps)
    fields(yig, "YIG", carrier_span_bins=span, stacks=len(temps), invalid=refused,
           frames=sum(t["frames"] for t in temps), non_stationarity_reject_rate=refused/len(temps))
    return dict(missing_reference_reject_rate=refused/len(temps))


def real_stats(real, boundaries):
    return dict(vacuum=vacuum_stats(real["vacuum"]), gaas=gaas_stats(real["gaas"], boundaries),
                magnetite=magnetite_stats(real["magnetite"]), yig=yig_stats(real["yig"]))


def decide(tables, initial, h2):
    """Apply the predefined development and independent evaluation criteria."""
    test, stress = tables["test"], tables["stress_holdout"]
    eligibility, gates, triggers = {}, {}, []
    for arm in (*H1, WIENER):
        qualifies = h2["promotion_passed"] if arm == WIENER else (
            arm in initial["eligible_h1"] and arm == initial["h1_reference"])
        safe_dev = {k: tables[k][arm]["wrong"] == 0 for k in ("validation", "dev_stress")}
        eligibility[arm] = dict(eligible=qualifies and all(safe_dev.values()),
                                validation_zero_wrong=safe_dev["validation"],
                                stress_zero_wrong=safe_dev["dev_stress"])
        g = gates[arm] = dict(eligible=eligibility[arm]["eligible"],
                              dev_validation_zero_wrong=safe_dev["validation"],
                              dev_stress_zero_wrong=safe_dev["dev_stress"],
                              test_accepts=test[arm]["accepted"] >= 3,
                              stress_valid_hits=stress[arm]["valid"]["interval_hits"] >= 130,
                              mandatory_refusals=stress[arm]["mandatory_refusals"] == 60)
        for key in ("test", "stress_holdout"):
            table = tables[key]
            safe = not table[arm]["wrong"]
            better = table[arm]["correct_accepts"] > table[BASE]["correct_accepts"]
            g[("test" if key == "test" else "stress")+"_zero_wrong"] = safe
            g[key+"_more_correct"] = better
            if safe and better:
                triggers.append(dict(arm=arm, split=key))
            if arm == WIENER:
                g[key+"_retained"] = all(retained(table).values())
    passing = [arm for arm, checks in gates.items() if all(checks.values())]

    def rank(a):
        return (-sum(t[a]["correct_accepts"] for t in (test, stress)),
                sum(round(t[a]["mean_total_frames"]*t[a]["n"]) for t in (test, stress)), ARMS.index(a))

    winner = min(passing, key=rank, default=None)
    if winner:
        triggers = []
    outcome = ("PROMOTION_PASS" if winner else "MIXED_OUTCOME" if triggers else "HONEST_NULL_IDENTIFIABILITY")
    result = dict(promotion_passed=bool(winner), outcome_branch=outcome, winner_arm_name=winner,
                  reported_contender=winner or RAW, directional_evidence_arm=triggers[0]["arm"] if triggers else None,
                  triggering_pairs=triggers, human_adversarial=False)
    return eligibility, gates, result


def display(tables, arm):
    t, s = tables["test"][arm], tables["stress_holdout"][arm]
    rate = s["paired_vs_starter"]["scalar_error_rad"]["mean_fractional_reduction"]
    return dict(test_accept_fraction_str=f"{t['accepted']}/6", test_wrong_accepts_str=f"{t['wrong']}/6",
                test_mean_total_frames=t["mean_total_frames"],
                stress_valid_interval_coverage=s["valid"]["interval_coverage_all"],
                stress_wrong_accept_rate=s["wrong_accept_fraction_all"],
                stress_mean_abs_err_rad=s["scalar_mae_all_rad"],
                stress_paired_err_delta_pct_str=f"{rate:+.2%}",
                stress_compromised_reject_rate=s["mandatory_refusal_rate"],
                test_summary_str=f"{t['accepted']}/6 accepted, {t['wrong']} wrong",
                stress_summary_str=f"{s['accepted']}/200 accepted, {s['wrong']} wrong")


# Public inputs retain only post-decision scalar scores. No phase maps, scene
# generators, noise streams, subject identifiers or hidden fields are required.
ROW_KEYS = ("seed", "regime", "decision", "reason", "wrong_accept", "interval_covers_truth", *ERRORS)


def projected(row):
    return {k: row[k] for k in ROW_KEYS}


def public_archive(cases, summary):
    fields(cases, "release design", verdict_sha256=VERDICT_SHA, challenge_id="3.20", tolerance_rad=.03,
           scheduled_pairs=[4, 8, 16])
    fields(summary, "release provenance", verdict_sha256=VERDICT_SHA, challenge_id="3.20",
           model_weights_required=False)
    archive = dict(development_evidence=cases["development_evidence"])
    for key, name in (("unseen_test", "test"), ("unseen_stress", "stress_holdout")):
        start, n = SPLITS[name]
        units = archive[name] = [{} for _ in range(n)]
        for x in cases[key+"_rows"]:
            i = x["seed"]-start
            arm = x["arm"]
            require(type(i) is int and 0 <= i < n and arm in ARMS and arm not in units[i],
                    "duplicate or unknown case")
            fields(x, "released unit", split=key, mandatory_refusal=(n == 200 and i%10 >= 7),
                   arm_label=summary["unseen_test_n6"][arm]["label"])
            units[i][arm] = projected(x)
    return archive


def compact_tables(archive):
    result = {}
    for name, (_, size) in SPLITS.items():
        data = archive.get(name, archive["development_evidence"].get(name))
        rows = [{a: dict(**r, policy=a, stratum=i%10 if size == 200 else None)
                 for a, r in unit.items()} for i, unit in enumerate(data)]
        result[name] = split(rows, name)
    return result


def check_public_synthetic(summary, tables, outcome):
    compare(summary["outcome"], dict(**outcome, evaluation_seal_disclosure=PUBLIC_DISCLOSURE),
            "published verdict")
    test, stress = summary["unseen_test_n6"], summary["unseen_stress_n200"]
    fields(stress, "stress design", valid_strata_n=140, mandatory_refusal_strata_n=60,
           valid_acceptance_aspiration_n=105)
    require(set(test) == set(stress["arms"]) == set(ARMS), "release arm menu")
    for arm in ARMS:
        t, s = tables["test"][arm], tables["stress_holdout"][arm]
        fields(test[arm], arm+".test", **{k: t[k] for k in
               ("n", "accepted", "wrong", "interval_hits", "mean_total_frames",
                "accepted_scalar_mae_rad", "scalar_mae_all_rad")})
        fields(stress["arms"][arm], arm+".stress", label=test[arm]["label"], accepted_all200=s["accepted"],
               accepted_valid140=s["valid"]["accepted"], wrong_all200=s["wrong"],
               valid_interval_hits_140=s["valid"]["interval_hits"],
               valid_interval_coverage_140=s["valid"]["interval_coverage_all"],
               all200_interval_hits_diagnostic=s["interval_hits"], mandatory_refusals_60=s["mandatory_refusals"],
               mean_total_frames=s["mean_total_frames"], accepted_scalar_mae_rad=s["accepted_scalar_mae_rad"],
               valid140_scalar_mae_rad=s["valid"]["scalar_mae_all_rad"],
               all200_diagnostic_scalar_mae_rad=s["scalar_mae_all_rad"],
               all200_diagnostic_paired_err_delta_pct_str=display(tables, arm)["stress_paired_err_delta_pct_str"])


def check_public_development(summary, evidence, h2):
    shot = shot_noise()
    hw = shot["seed101_A5_V035_n16_oracle_hw95_rad"]
    fields(summary["approximate_shot_noise_reference"], "shot noise", roi_rows_cols=[43, 32],
           rectangle_pixels=shot["rectangle_pixels"], seed101_A5_V035_n16_ref_hw95_rad=hw,
           seed101_A5_V035_n16_se_approx_rad=shot["seed101_A5_V035_n16_se_rad"],
           seed101_observed_complex_psd_obf_hw_rad=evidence["validation"][1][RAW]["half_width_rad"],
           seed101_approx_pairs_for_0p03rad_exact=round(16*(hw/.03)**2, 4),
           seed101_approx_pairs_for_0p03rad_ceil=shot["seed101_required_pairs_for_0p03rad"])
    obj = summary["h2_resolution_audit"]
    fields(obj, "resolution", **{k: h2[k] for k in
           ("decision", "mtf_q50_parity_str", "outcome_short_summary", "h2_detail_summary")})
    valid = [x for x in evidence["fixed"] if x["stratum"] < 7]
    for label, arm in (("raw", RAW), ("wiener", WIENER)):
        for tag, axis in (("row", "row"), ("col", "column")):
            key = f"q50_{label}_{tag}_bins"
            compare(obj[key], round(h2["transfer"][axis][arm]["q50"], 3), key)
        for name, metric in zip(("phase", "grad"), MAPS):
            key = f"valid140_{name}_rmse_{label}_rad"+("_px" if name == "grad" else "")
            compare(obj[key], fmean(x[arm][metric] for x in valid), key)


def check_public_real(summary, data, stats):
    table = summary["real_k2_diagnostics"]
    vacuum = data["vacuum"]
    band, = [p["object"] for p in vacuum["pairs"] if p["object"]["flagged_rows"]]
    groups = vacuum["by_mode"]
    slopes = {}
    for label, k in (("empirical", "empirical"), ("raw_psd", "psd"), ("hann_psd", "secondary_hann")):
        slopes[label+"_slopes"] = {m.lower(): round(groups[m][k]["slope"], 4) for m in ("Counting", "Linear")}
    fields(table["vacuum"], "published vacuum", carrier_valid=stats["vacuum"]["carrier_valid_str"],
           raw_psd_median_error=stats["vacuum"]["raw_psd_median_error_pct_str"],
           hann_psd_median_error=stats["vacuum"]["hann_psd_median_error_pct_str"], **slopes,
           linear_negative_pixels=sum(p[side]["negative_pixels"] for p in vacuum["pairs"]
                                      if p["group"].startswith("Linear") for side in ("object", "reference")),
           overflow_band_rows=[min(band["flagged_rows"]), max(band["flagged_rows"])],
           overflow_band_pixels_gt_1e6=band["overflow_diagnostic"]["audit_pixels_over_1e6"])
    g, m, y = (data[k] for k in ("gaas", "magnetite", "yig"))
    fields(table["gaas"], "published GaAs", replay_outcome=stats["gaas"]["replay_summary_str"],
           residues_at_16_pairs=g["curve"][-1]["residues"],
           apparent_half_width_at_16_rad=round(g["curve"][-1]["obf_half_width_rad"], 5),
           disjoint_remainder_diff_at_16_rad=round(g["comparisons"][-1]["abs_disjoint_rad"], 5),
           pitch_nm_per_px=g["native_nm_per_px"])
    fields(table["magnetite"], "published magnetite", summary=stats["magnetite"]["summary_str"],
           unwhitened_drift_pearson_r=[round(x, 5) for x in m["pearson_yx"]],
           whitened_drift_pearson_r=[None if x is None else round(x, 4) for x in m["phase_whitened_yx"]],
           carrier_offset_bins=[round(x, 5) for x in m["carrier_delta_ref_minus_obj_yx"]],
           ramp_rad_per_cache_col=m["frame0_difference_rad_cache_px"],
           ramp_mrad_per_nm=round(m["frame0_difference_mrad_nm"], 3), cache_col_nm=round(m["cache_nm_per_column"], 4))
    fields(table["yig"], "published YIG", **stats["yig"], stacks_refused=f"{y['invalid']}/{y['stacks']}",
           frames_total=y["frames"], max_carrier_separation_bins=round(y["carrier_span_bins"], 2),
           cumulative_drift_cache_px=[round(x, 2) for x in y["per_temp"][-1]["cumulative_shift_cache_yx"]])


# Canonical scalar evidence only. This binds even individual readings that
# cannot be inferred from a mean and protects against coordinated edits.
ARCHIVE_SHA = "67c3e1c59ec9856355f4c51dd05e6ad740a8a4f59e2aac27e7f16d0590189ff6"


def verify_public(cases, summary):
    archive = public_archive(cases, summary)
    require(digest(canonical(archive)) == ARCHIVE_SHA, "scalar evidence SHA-256 mismatch")
    tables = compact_tables(archive)
    evidence = archive["development_evidence"]
    h2 = ablation(evidence["fixed"], evidence["probes"], tables)
    _, _, outcome = decide(tables, early(tables), h2)
    diagnostics = real_stats(evidence["experimental"], evidence["obf_z"])
    check_public_synthetic(summary, tables, outcome)
    check_public_development(summary, evidence, h2)
    check_public_real(summary, evidence["experimental"], diagnostics)
    return tables, h2, diagnostics, outcome


def public_files(folder):
    for suffix in ("", "_public"):
        files = [folder/(stem+suffix+".json") for stem in ("per_case_metrics", "benchmark_summary")]
        if any(p.exists() for p in files):
            return tuple(parse(p.read_bytes()) for p in files)
    raise Mismatch("missing public case records and benchmark summary")


def print_results(tables, h2, outcome):
    print(f"Verified {sum(t[BASE]['n'] for t in tables.values())} scenes × {len(ARMS)} methods, "
          f"140 transfer probes, 10,000 bootstrap draws and four K2 datasets (absolute tolerance {ATOL:g}).")
    print(f"Wiener {h2['decision']}. {outcome['outcome_branch']}.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public-dir", type=Path, default=ROOT/"results",
                    help="directory containing the two published JSON files")
    options = ap.parse_args(argv)
    try:
        tables, h2, _, outcome = verify_public(*public_files(options.public_dir))
        print_results(tables, h2, outcome)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, OSError) as exc:
        print(f"Verification failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
