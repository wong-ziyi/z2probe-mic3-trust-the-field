"""Paired scalar statistics, with explicit populations and refusal accounting."""
from collections import Counter
from statistics import mean, median

from mic_agent.holo_3_20_eval import CONTROLS, H1, summarize

ERRORS = ("scalar_error_rad", "measurement_error_rad", "phase_rmse_rad",
          "gradient_rmse_rad_per_pixel", "total_frames", "half_width_rad")


def exact_zero_upper(n):
    """One-sided 95% common-risk binomial upper limit for zero events."""
    return 1 - .05**(1/n) if n else None


def paired(first, second, key):
    """Compare lower-is-better values from the same seeds."""
    baseline = {r["seed"]: r[key] for r in first}
    candidate = {r["seed"]: r[key] for r in second}
    if len(baseline) != len(first) or len(candidate) != len(second) or baseline.keys() != candidate.keys():
        raise ValueError("unpaired or duplicate seed")
    delta = {str(s): baseline[s] - candidate[s] for s in sorted(baseline)}
    ratios = [delta[str(s)] / baseline[s] for s in sorted(baseline) if baseline[s] != 0]
    return dict(n=len(delta), baseline_mean=mean(baseline.values()) if baseline else None,
                arm_mean=mean(candidate.values()) if candidate else None,
                mean_delta=mean(delta.values()) if delta else None,
                mean_fractional_reduction=mean(ratios) if ratios else None,
                zero_denominators=len(delta)-len(ratios), delta_by_seed=delta,
                wins=sum(x > 0 for x in delta.values()), ties=sum(x == 0 for x in delta.values()),
                losses=sum(x < 0 for x in delta.values()))


def comparisons(first, second):
    result = {name: paired(first, second, name) for name in ERRORS}
    common = {r["seed"] for r in first if r["decision"] == "accept"} & {
        r["seed"] for r in second if r["decision"] == "accept"}
    result["accepted_intersection_scalar_error_rad"] = paired(
        [r for r in first if r["seed"] in common],
        [r for r in second if r["seed"] in common], "scalar_error_rad")
    return result


def population(rows):
    stats = summarize(rows)
    stats.update(interval_hits=sum(r["interval_covers_truth"] for r in rows),
                 correct_accepts=stats["accepted"]-stats["wrong"],
                 reasons=dict(Counter(r["reason"] for r in rows)))
    if stats["wrong"] == 0:
        stats.update(zero_wrong_upper_95_all=exact_zero_upper(len(rows)),
                     zero_wrong_upper_95_accepted=exact_zero_upper(stats["accepted"]))
    return stats


def split_report(records, arms, stress):
    """records is an ordered list of dictionaries mapping arm to terminal row."""
    if len(records) != (200 if stress else 6):
        raise ValueError("split size")
    by_arm = {arm: [record[arm] for record in records] for arm in arms}
    if "starter_quality_gate" not in by_arm:
        raise ValueError("missing comparator")
    expected = [r["seed"] for r in by_arm["starter_quality_gate"]]
    if len(set(expected)) != len(records):
        raise ValueError("repeated scene")
    report = {}
    for arm, rows in by_arm.items():
        if [r["seed"] for r in rows] != expected:
            raise ValueError("mismatched seeds")
        for row in rows:
            if row["policy"] != arm or row["decision"] not in ("accept", "invalid"):
                raise ValueError("invalid arm or nonterminal record")
            if type(row["interval_covers_truth"]) is not bool or type(row["wrong_accept"]) is not bool:
                raise ValueError("non-Boolean score")
        stats = population(rows)
        stats["paired_vs_starter"] = comparisons(by_arm["starter_quality_gate"], rows)
        if stress:
            groups = [[r for r in rows if r["stratum"] == i] for i in range(10)]
            if any(len(group) != 20 for group in groups):
                raise ValueError("stratum imbalance")
            valid = [r for r in rows if r["stratum"] < 7]
            invalid = [r for r in rows if r["stratum"] >= 7]
            refused = sum(r["decision"] == "invalid" for r in invalid)
            stats.update(valid=population(valid), mandatory_refusals=refused,
                         mandatory_refusal_rate=refused/60,
                         by_regime={g[0]["regime"]: population(g) for g in groups})
            if arm not in CONTROLS:
                def over(group):
                    values = [r["R_over"] for r in group]
                    return dict(n=len(values), median=median(values), mean=mean(values))
                stats["R_over"] = dict(stationary_valid=over(valid), drift=over(groups[8]),
                                       by_regime={g[0]["regime"]: over(g) for g in groups})
                power = {}
                for side in ("obj", "ref"):
                    values = [r["history"][0][side]["power"] for r in groups[7]]
                    power[side] = dict(n=len(values), mean=mean(values), median=median(values),
                                       negatives=sum(x < 0 for x in values), values=values)
                stats["zero_visibility_signed_cross_power_at_4"] = power
        report[arm] = stats
    return report


def early(validation, stress):
    checks = {}
    for arm in H1:
        v, s = validation[arm], stress[arm]
        checks[arm] = dict(validation_accepts=v["accepted"] >= 3, validation_safe=v["wrong"] == 0,
                           stress_valid_coverage=s["valid"]["interval_hits"] >= 130,
                           stress_wrong_limit=s["wrong"] <= 10,
                           mandatory_refusals=s["mandatory_refusals"] == 60)
    eligible = [a for a in H1 if all(checks[a].values())]
    def rank(a):
        return (stress[a]["wrong"], -validation[a]["accepted"], -stress[a]["correct_accepts"],
                stress[a]["mean_total_frames"], H1.index(a))
    reference = min(eligible, key=rank) if eligible else "complex_psd_obf"
    return dict(early_gates=checks, early_passed=bool(eligible), eligible_h1=eligible,
                h1_reference=reference, descriptive_only=not eligible,
                promotion_gates={a: dict(**checks[a], dev_zero_wrong=stress[a]["wrong"] == 0,
                                         protected_evidence_available=False) for a in H1},
                promotion_passed=False, outcome_branch=None, winner_arm_name=None,
                reported_contender=reference, directional_evidence_arm=None, triggering_pairs=[])
