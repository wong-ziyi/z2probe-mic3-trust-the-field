"""Independent implementation of the three fixed-aperture starter decisions."""
import numpy as np
from scipy.stats import t

CONTROLS = ("always_4", "always_16", "starter_quality_gate")


def contrast(image):
    height, width = image.shape
    strip = image[height // 3 : 2 * height // 3]
    left, right = [strip[:, i * width // 8 : (i + 2) * width // 8] for i in (1, 5)]
    return float(right.mean() - left.mean())


def aperture(shape):
    fy, fx = (np.fft.fftfreq(dim) * dim for dim in shape)
    q = np.hypot(fy[:, None], fx)
    return 0.5 + 0.5 * np.cos(np.pi * np.clip(q - 4, 0, 4) / 4)


def waves(stack, hint):
    h, w = stack.shape[-2:]
    row, col = np.indices((h, w))
    ky, kx = hint
    oscillator = np.exp(-2j * np.pi * (ky * row / h + kx * col / w))
    return np.fft.ifft2(np.fft.fft2(stack.astype(float) * oscillator) * aperture((h, w)))


def starter(object_frames, ref_frames, optional_carrier_hint=(0, 28)):
    """Compute a single look. The caller selects the fixed or sequential action."""
    stacks = object_frames, ref_frames
    a, b = [waves(s, optional_carrier_hint) for s in stacks]
    fringe = [
        2 * np.abs(w).mean(axis=(1, 2)) / s.astype(float).mean(axis=(1, 2))
        for w, s in zip((a, b), stacks)
    ]
    strength = float(np.median(np.minimum(*fringe)))
    maps = np.unwrap(np.unwrap(np.angle(a * b.conj()), axis=1), axis=2)
    maps -= maps.mean(axis=(1, 2), keepdims=True)
    scalars = np.array([contrast(p) for p in maps])
    n = len(scalars)
    width = float(t.ppf(1 - 0.05 / 6, n - 1) * scalars.std(ddof=1) / np.sqrt(n))
    if strength < 0.08:
        action, reason = "invalid", "weak_sideband"
    elif width <= 0.03:
        action, reason = "accept", "width_threshold"
    elif n == 16:
        action, reason = "invalid", "precision_budget_exhausted"
    else:
        action, reason = "acquire_more", "precision"
    return maps.mean(axis=0), dict(estimate_rad=float(scalars.mean()), half_width_rad=width,
                                  visibility=strength, decision=action, reason=reason)
