"""Split-half spectral Wiener ablation for fixed-aperture phase recovery."""
import numpy as np

from mic_agent.holo_3_20_baselines import contrast, waves
from mic_agent.holo_3_20_core import recover


def shrink(stack):
    """Estimate a common radial gain from odd/even complex-wave means.

    Re(A B*) estimates signal power, |A-B|²/4 estimates noise in (A+B)/2.
    Pool by nearest FFT radius and leave the piston coefficient untouched.
    """
    if len(stack) % 2:
        raise ValueError("equal disjoint halves required")
    a, b = [np.fft.fft2(stack[i::2].mean(axis=0)) for i in range(2)]
    y, x = (np.fft.fftfreq(d)*d for d in a.shape)
    radius = np.hypot(y[:, None], x)
    ring = np.rint(radius).astype(int)

    def pool(values):
        return np.bincount(ring.ravel(), weights=values.ravel())

    signal = np.maximum(pool((a*b.conj()).real), 0)
    noise = pool(abs(a-b)**2)/4
    gain = np.divide(signal, signal+noise, out=np.zeros_like(signal), where=signal+noise > 0)
    gain[0] = 1.
    filtered = np.where(radius < 8, (a+b)*.5 * gain[ring], 0.)
    return np.fft.ifft2(filtered), gain[:9].tolist()


def wiener(object_frames, ref_frames, optional_carrier_hint=(0, 28), *, reference):
    """Keep raw OBF widths and quality checks, recompute the estimate and residues.

    The raw interval is recentered, never narrowed on the strength of denoising.
    Empirical coverage of this transfer is an explicit test.
    """
    hint = optional_carrier_hint
    raw, report = reference(object_frames, ref_frames, hint)
    if raw is None:
        return raw, report
    ma, ga = shrink(waves(object_frames, hint))
    mb, gb = shrink(waves(ref_frames, hint))
    phase, count = recover(ma, mb)
    report.update(estimate_rad=contrast(phase), wiener_residues=count,
                  gain_obj=ga, gain_ref=gb)
    if count and report["decision"] == "accept":
        report.update(decision="invalid" if len(object_frames) == 16 else "acquire_more",
                      reason="denoised_phase_residues")
    return phase, report
