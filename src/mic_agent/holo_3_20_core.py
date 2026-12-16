"""Fixed-resolution complex wave optics and first-order noise propagation."""
import numpy as np
from skimage.restoration import unwrap_phase

from mic_agent.holo_3_20_baselines import aperture, contrast, waves


def cross_power(stack):
    """Signed mean cross-power per pixel, O(n) without an n by n matrix."""
    n = len(stack)
    mean = stack.mean(axis=0)
    scatter = np.mean(np.abs(stack - mean)**2) * n / (n - 1)
    power = np.mean(np.abs(mean)**2) - scatter / n
    return float(power), float(scatter)


def residues(angles):
    """Number of plaquettes with nonzero wrapped circulation."""
    def diff(axis):
        return (np.diff(angles, axis=axis) + np.pi) % (2*np.pi) - np.pi
    dx, dy = diff(1), diff(0)
    curl = dx[:-1] + dy[:, 1:] - dx[1:] - dy[:, :-1]
    return int(np.count_nonzero(np.abs(curl) > np.pi))


def recover(a, b):
    wrapped = np.angle(a * b.conj())
    count = residues(wrapped[8:-8, 8:-8])
    phase = unwrap_phase(wrapped, rng=0)
    return phase - phase.mean(), count


def mask(shape):
    """Signed weights of the fixed right-minus-left measurement."""
    h, w = shape
    m = np.zeros(shape)
    for column, sign in ((1, -1.), (5, 1.)):
        box = m[h//3:2*h//3, column*w//8:(column+2)*w//8]
        box[:] = sign / box.size
    return m


def carrier_valid(shape, hint, radius=8):
    return (np.hypot(*hint) > 2 * radius and
            all(abs(k) + radius < dim / 2 for dim, k in zip(shape, hint)))


def spectrum(stack, hint):
    """Power spectrum in squared intensity units and local log-parabolic peak."""
    h, w = stack.shape[1:]
    cy, cx = hint
    y, x = np.ogrid[-h//2:h-h//2, -w//2:w-w//2]
    plus = np.hypot(y-cy, x-cx)
    minus = np.hypot(y+cy, x+cx)
    ps = np.fft.fftshift(np.mean(np.abs(np.fft.fft2(stack))**2, axis=0)) / (h*w)
    # Compare nearby empty frequencies on either side, excluding DC and both images.
    annulus = (plus > 10) & (plus <= 19) & (minus > 10) & (np.hypot(y, x) > 10)
    noise = float(max(ps[annulus].mean(), 1e-24))
    i, j = np.unravel_index(np.argmax(np.where(plus <= 6, ps, -1)), ps.shape)

    def offset(values):
        l, c, r = np.log(np.maximum(values, 1e-24))
        denom = l + r - 2*c
        return float(np.clip(.5*(l-r)/denom, -.5, .5)) if denom < 0 else 0.

    peak = (float(i - h//2 + offset(ps[i-1:i+2, j])),
            float(j - w//2 + offset(ps[i, j-1:j+2])))
    return noise, peak, float(ps[i, j] / noise)


def influence_kernel(mean, hint, weights):
    """Derivative of the scalar with respect to every real input pixel.

    m^T Im(dW/W) = Im((H*(m/W))^T diag(oscillator) dI).
    The cosine aperture is real and even. Squaring this real derivative
    preserves within-frame correlations and both phase quadratures.
    """
    h, w = mean.shape
    y, x = np.ogrid[:h, :w]
    oscillator = np.exp(-2j*np.pi*(hint[0]*y/h + hint[1]*x/w))
    inverse = np.divide(weights, mean, out=np.zeros_like(mean), where=np.abs(mean) > 1e-14)
    filtered = np.fft.ifft2(aperture(mean.shape) * np.fft.fft2(inverse))
    return np.imag(filtered * oscillator)


def linear_variances(a, b, ma, mb, hint, noise_a, noise_b):
    """Return PSD-propagated and linearized delete-one variances of the mean."""
    n = len(a)
    m = mask(ma.shape)
    anchor = sum(noise * np.sum(influence_kernel(wave, hint, m)**2)
                 for wave, noise in ((ma, noise_a), (mb, noise_b))) / n

    def influence(stack, center):
        ratio = np.divide(stack, center, out=np.zeros_like(stack), where=np.abs(center)>1e-14)
        return np.sum(m * ratio.imag, axis=(1, 2))

    psi = influence(a, ma) - influence(b, mb)
    return float(anchor), float(psi.var(ddof=1) / n)


def stationarity(stack, power):
    """Short and long lag alignment, phase step and within-stack frequency drift."""
    def lag(k):
        return np.mean(stack[k:]*stack[:-k].conj())

    short, long = lag(1), lag(len(stack)//2)
    scale = max(power, 1e-18)
    decay = float((short.real - long.real) / scale)
    step = float(abs(np.angle(short)))

    def center(part):
        # Adjacent-pixel phase statistics estimate spectral centroid in FFT bins.
        return np.array([np.angle(np.mean(np.roll(part, -1, axis=axis) * part.conj()))
                         * part.shape[axis] / (2*np.pi) for axis in (1, 2)])

    early, late = np.split(stack, 2)
    drift = float(np.linalg.norm(center(early) - center(late)))
    return decay, step, drift


def analyze(object_frames, ref_frames, hint):
    """Wave stacks, means and observed diagnostics shared by the three arms."""
    output = []
    for frames in (object_frames, ref_frames):
        noise, peak, ratio = spectrum(frames, hint)
        stack = waves(frames, hint)
        power, scatter = cross_power(stack)
        strength = 2*np.sqrt(max(power, 0.)) / max(float(frames.mean()), 1e-12)
        snr = len(stack) * power / max(scatter, 1e-18)
        decay, step, drift = stationarity(stack, power)
        output.append((stack, dict(
            power=power, noise_psd=noise, peak=peak, peak_ratio=ratio,
            fringe=float(strength), snr=float(snr), lag_decay=decay,
            phase_step=step, drift_bins=drift)))
    (a, first), (b, second) = output
    return a, b, first, second
