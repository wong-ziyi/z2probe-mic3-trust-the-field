"""Evaluator for off-axis holography. Only development seeds are accessible here."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

import numpy as np

from mic_agent.holo_3_20_baselines import CONTROLS, contrast

LOOKS = (4, 8, 16)
LOOK_TIMEOUT = 60.0
SCENES = ((2, .35), (5, .35), (15, .35), (50, .35), (15, 0.), (50, .04))
H1 = ("complex_coherent_bonf", "complex_psd_obf", "complex_psd_avcs")
H2 = ("complex_wiener_matched", "holo_selfsup_matched")


def validation(seed):
    """Independent reproduction of the pinned starter validation law and RNG order."""
    if type(seed) is not int or seed not in range(100, 106):
        raise PermissionError("validation seeds only")
    level, amplitude = SCENES[seed - 100]
    rng = np.random.default_rng(seed)
    y, x = np.indices((128, 128)) / 128
    ax, ay = 2 * np.pi * x, 2 * np.pi * y
    field = (.25 + .15 * rng.random()) * np.sin(ax + rng.uniform(-.3, .3))
    field += .12 * np.sin(ay) * np.cos(ax)
    background = .12 * np.cos(ay) + .07 * np.sin(ax)
    fringe = 2 * np.pi * 28 * x + background

    def draw(angle):
        rate = level * (1 + amplitude * np.cos(angle))
        return rng.poisson(rate, (16, 128, 128)).astype("f4")

    return draw(fringe + field), draw(fringe), field


@contextmanager
def channel():
    """Exec a new interpreter without inherited evaluator state, env or working tree."""
    script = Path(__file__).with_name("holo_3_20_worker.py").resolve()
    env = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
        [sys.executable, "-I", "-B", str(script)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, cwd=tmp, env=env, close_fds=True,
    ) as process:
        try:
            os.set_blocking(process.stdin.fileno(), False)
            yield process
            process.stdin.close()
            if process.wait(timeout=30):
                raise RuntimeError("observation worker failed")
        except BaseException:
            process.kill()
            process.wait()
            raise


def _exchange(process, payload, size):
    """Use one wall-clock budget for writes, JSON header and the full map."""
    deadline = time.monotonic() + LOOK_TIMEOUT
    reader, writer = process.stdout.fileno(), process.stdin.fileno()

    def ready(reading):
        remaining = deadline - time.monotonic()
        if remaining > 0:
            r, w, _ = select.select([reader] if reading else [],
                                    [] if reading else [writer], [], remaining)
            if r or w:
                return
        process.kill()
        raise TimeoutError("observation worker exceeded per-look deadline")

    for part in payload:
        pending = memoryview(part)
        while pending:
            ready(False)
            pending = pending[os.write(writer, pending):]
    data = bytearray()
    end = -1
    while end < 0 or len(data) < end + 1 + size:
        ready(True)
        chunk = os.read(reader, 65536)
        if not chunk:
            raise EOFError("short observation response")
        data.extend(chunk)
        if end < 0:
            end = data.find(b"\n")
            if end > 65535 or (end < 0 and len(data) >= 65536):
                raise ValueError("oversized observation header")
    if len(data) != end + 1 + size:
        raise ValueError("unexpected phase byte length")
    return json.loads(data[:end]), data[end + 1:]


def decide(process, arm, objects, references, hint=(0, 28), *, fixed_look=None):
    if fixed_look is not None and (type(fixed_look) is not int or fixed_look != 16):
        raise ValueError("only the 16-pair map comparison is supported")
    if arm not in CONTROLS + H1 + H2:
        raise ValueError("unknown arm")
    if type(hint) is not tuple or hint != (0, 28) or any(type(x) is not int for x in hint):
        raise ValueError("fixed benchmark carrier required")
    if objects.shape != references.shape or objects.ndim != 3 or len(objects) != 16:
        raise ValueError("expected 16 matched pairs")
    schedule = {"always_4": (4,), "always_16": (16,)}.get(arm, LOOKS)
    if fixed_look is not None:
        schedule = (fixed_look,)
    history = []
    for n in schedule:
        payload = [json.dumps([arm, hint, objects[:n].shape]).encode() + b"\n"]
        payload.extend(np.asarray(s[:n], dtype="<f8").tobytes() for s in (objects, references))
        report, raw = _exchange(process, payload, 8 * objects[0].size)
        phase = np.frombuffer(raw, dtype="<f8").reshape(objects.shape[1:])
        if phase.shape != objects.shape[1:] or not np.isfinite(phase).all():
            raise ValueError("invalid phase")
        value, width = report["estimate_rad"], report["half_width_rad"]
        if not (math.isfinite(value) and math.isfinite(width) and width >= 0):
            raise ValueError("invalid interval")
        action = report["decision"]
        if action not in ("accept", "invalid", "acquire_more"):
            raise ValueError("invalid decision")
        report.update(object_frames=n, reference_frames=n, total_frames=2*n,
                      lower_rad=value-width, upper_rad=value+width)
        history.append(report)
        if action != "acquire_more":
            return phase, history
    raise ValueError("unresolved budget")


def score(arm, phase, history, truth):
    """The terminal decision is fixed before this function receives truth."""
    last = history[-1]
    if last["decision"] not in ("accept", "invalid"):
        raise ValueError("episode still active")
    interior = np.s_[8:-8, 8:-8]
    err = phase - truth
    err -= err.mean()
    dy, dx = [a-b for a, b in zip(np.gradient(phase), np.gradient(truth))]
    target = contrast(truth)
    absolute = abs(last["estimate_rad"] - target)
    return dict(
        policy=arm, **last, history=history, truth_rad=target,
        measurement_error_rad=abs(contrast(phase) - target), scalar_error_rad=absolute,
        phase_rmse_rad=float(np.sqrt(np.mean(err[interior]**2))),
        gradient_rmse_rad_per_pixel=float(np.sqrt(np.mean((dx**2 + dy**2)[interior]))),
        interval_covers_truth=last["lower_rad"] <= target <= last["upper_rad"],
        wrong_accept=last["decision"] == "accept" and absolute > .03,
    )


def summarize(rows):
    if not rows:
        raise ValueError("empty split")
    accepted = [r for r in rows if r["decision"] == "accept"]
    n, a = len(rows), len(accepted)
    wrong = sum(r["wrong_accept"] for r in rows)
    def mean(key, subset=rows):
        return float(np.mean([r[key] for r in subset])) if subset else None
    return dict(
        n=n, accepted=a, wrong=wrong, accepted_coverage=a/n,
        mean_total_frames=mean("total_frames"),
        accepted_measurement_mae_rad=mean("measurement_error_rad", accepted),
        accepted_scalar_mae_rad=mean("scalar_error_rad", accepted),
        scalar_mae_all_rad=mean("scalar_error_rad"),
        interval_coverage_all=mean("interval_covers_truth"),
        interval_coverage_accepted=mean("interval_covers_truth", accepted),
        mean_width_rad=2*mean("half_width_rad"),
        wrong_accept_fraction_all=wrong/n, wrong_accept_fraction_accepted=wrong/a if a else None,
        phase_rmse_rad=mean("phase_rmse_rad"),
        gradient_rmse_rad_per_pixel=mean("gradient_rmse_rad_per_pixel"),
    )
