"""Prefix-only decisions. No evaluation state or generator dependencies."""
from functools import partial

import numpy as np
from scipy.stats import chi2, t

from mic_agent.holo_3_20_baselines import contrast
from mic_agent.holo_3_20_core import analyze, carrier_valid, linear_variances, recover
from mic_agent.holo_3_20_denoise import wiener

OBF = {4: 3.9199279690799274, 8: 2.773952545244523, 16: 1.9793718757517902}


def critical(method, n):
    if method == "bonf":
        return float(t.ppf(1 - .05/6, n-1))
    if method == "obf":
        return OBF[n]
    if method != "avcs":
        raise ValueError("unknown interval")
    # Two-sided Gaussian mixing over a unit-variance score, rho=4 pair units.
    # Valid for a predictable sub-Gaussian proxy. The estimated phase proxy
    # below is a plug-in approximation and requires empirical calibration.
    return float(np.sqrt((1 + 4/n) * np.log((1 + n/4) / .05**2)))


def failure(shape, hint, diagnostics, ratio, n, residue_count):
    first, second = diagnostics
    if min(d["fringe"] for d in diagnostics) < .08:
        return "weak_sideband"
    if min(d["peak_ratio"] for d in diagnostics) < 8:
        return "low_peak_contrast"
    if any(not carrier_valid(shape, d["peak"]) for d in diagnostics):
        return "carrier_geometry"
    if np.linalg.norm(np.subtract(first["peak"], second["peak"])) > .65:
        return "carrier_mismatch"
    if any(np.linalg.norm(np.subtract(d["peak"], hint)) > 1.0 for d in diagnostics):
        return "carrier_outside_hint"
    if any(d["phase_step"] > .45 or d["lag_decay"] > .65 or
           d["drift_bins"] > .7 for d in diagnostics):
        return "non_stationary"
    if (n-1)*ratio > chi2.ppf(.999, n-1):
        return "overdispersion"
    if min(d["snr"] for d in diagnostics) < 10:
        return "linearization_snr"
    if residue_count:
        return "phase_residues"
    return ""


def policy(object_frames, ref_frames, optional_carrier_hint=(0, 28), *, method):
    hint = optional_carrier_hint
    if ref_frames is None:
        return None, dict(decision="invalid", reason="non_stationary_or_unreferenced")
    n = len(object_frames)
    if not carrier_valid(object_frames.shape[1:], hint):
        return None, dict(decision="invalid", reason="carrier_geometry")
    a, b, obj, ref = analyze(object_frames, ref_frames, hint)
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    phase, count = recover(ma, mb)
    psd, jk = linear_variances(a, b, ma, mb, hint, obj["noise_psd"], ref["noise_psd"])
    ratio = jk / max(psd, 1e-30)
    variance = jk if method == "bonf" else max(psd, jk)
    width = float(critical(method, n) * np.sqrt(variance))
    reason = failure(ma.shape, hint, (obj, ref), ratio, n, count)
    if reason:
        decision = ("acquire_more" if n < 16 and reason in
                    ("linearization_snr", "phase_residues") else "invalid")
    elif width <= .03:
        decision, reason = "accept", "width_threshold"
    elif n < 16:
        decision, reason = "acquire_more", "precision"
    else:
        decision, reason = "invalid", "precision_budget_exhausted"
    return phase, dict(estimate_rad=contrast(phase), half_width_rad=width,
                       decision=decision, reason=reason, v_psd=psd, v_jk=jk,
                       R_over=ratio, residue_count=count, obj=obj, ref=ref)


POLICIES = {
    "complex_coherent_bonf": partial(policy, method="bonf"),
    "complex_psd_obf": partial(policy, method="obf"),
    "complex_psd_avcs": partial(policy, method="avcs"),
}
POLICIES["complex_wiener_matched"] = partial(wiener, reference=POLICIES["complex_psd_obf"])
