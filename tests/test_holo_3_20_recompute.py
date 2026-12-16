"""Adversarial checks against scalar evidence. No simulator or experimental input."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import recompute_benchmark_stats_3_20 as stats


def change(obj, path, replacement):
    for part in path[:-1]:
        obj = obj[part]
    obj[path[-1]] = replacement


def test_numeric_comparator_strict_types_and_absolute_tolerance():
    stats.compare(1.0000009, 1., "small")
    for actual, expected in ((1.0000011, 1.), (100000.01, 100000.), (1, True), (False, 0),
                             (None, 0.), (1., 1), (float("nan"), 0.), (True, 1.)):
        with pytest.raises(stats.Mismatch):
            stats.compare(actual, expected, "mutant")


@pytest.mark.parametrize("blob", [b'{"n":1,"n":2}', b'NaN', b'Infinity', b'-1e400'])
def test_invalid_json_is_fatal(blob):
    with pytest.raises(stats.Mismatch):
        stats.parse(blob)


def test_paired_zero_baselines_and_intersection():
    rows = [{"seed": 1, "x": 0.}, {"seed": 2, "x": 4.}]
    altered = [{"seed": 1, "x": 1.}, {"seed": 2, "x": 2.}]
    result = stats.paired(rows, altered, "x")
    assert result["wins"] == result["losses"] == result["zero_denominators"] == 1
    assert result["mean_fractional_reduction"] == .5
    assert stats.paired([], [], "x")["mean_delta"] is None
    with pytest.raises(stats.Mismatch):
        stats.paired(rows, altered[::-1], "x")


def released():
    folder = ROOT/"results" if (ROOT/"results").is_dir() else ROOT/"submission/challenge_3_20"
    return stats.public_files(folder)


def test_published_summary():
    stats.verify_public(*released())


def test_published_disclosure_key_is_exact():
    cases, summary = released()
    outcome = summary["outcome"]
    value = outcome.pop("evaluation_seal_disclosure")
    assert value == ("Automated evaluator-isolated stress seed salt provisioned before code "
                     "freeze — not human-adversarial")
    outcome["unexpected_disclosure"] = value
    with pytest.raises(stats.Mismatch, match="published verdict"):
        stats.verify_public(cases, summary)


@pytest.mark.parametrize(("path", "replacement"), [
    ((0, "unseen_test_rows", 0, "total_frames"), 7),
    ((0, "unseen_stress_rows", 0, "mandatory_refusal"), 0),
    ((0, "development_evidence", "probes", 0, "frequency"), 0),
    ((0, "development_evidence", "fixed", 0, stats.WIENER, "phase_rmse_rad"), 0.),
    ((1, "unseen_test_n6", stats.BASE, "wrong"), 5),
    ((1, "unseen_stress_n200", "arms", stats.RAW, "accepted_valid140"), 199),
    ((1, "outcome", "winner_arm_name"), stats.WIENER),
    ((1, "outcome", "evaluation_seal_disclosure"), "Human-adversarial salt"),
    ((1, "verdict_sha256"), "0"*64),
    ((1, "h2_resolution_audit", "q50_raw_row_bins"), 5.9),
    ((1, "real_k2_diagnostics", "magnetite", "ramp_mrad_per_nm"), -.72),
    ((1, "approximate_shot_noise_reference", "rectangle_pixels"), 1344),
])
def test_release_mutations(path, replacement):
    pair = released()
    change(pair, path, replacement)
    with pytest.raises(stats.Mismatch):
        stats.verify_public(*pair)
