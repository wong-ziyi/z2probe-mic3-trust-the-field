"""Observation-only subprocess. No scene generator, score, seed or future frame."""
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic_agent.holo_3_20_baselines import CONTROLS, starter


def dispatch(arm, o, r, hint):
    if arm in CONTROLS:
        phase, report = starter(o, r, hint)
        if arm != CONTROLS[2]:
            report.update(decision="accept", reason="fixed")
        return phase, report
    from mic_agent.holo_3_20_policies import POLICIES
    return POLICIES[arm](o, r, hint)


def main():
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    while line := src.readline():
        arm, hint, shape = json.loads(line)
        o, r = (np.frombuffer(src.read(8 * int(np.prod(shape))), dtype="<f8").reshape(shape) for _ in range(2))
        phase, report = dispatch(arm, o, r, tuple(hint))
        if any(k.startswith(("holo_challenge", "mic_agent.holo_3_20_eval",
                             "mic_agent.holo_3_20_sf2")) for k in sys.modules):
            raise RuntimeError("evaluator import")
        phase = np.asarray(phase, dtype="<f8")
        if phase.shape != tuple(shape[1:]) or not np.isfinite(phase).all():
            raise ValueError("invalid phase response")
        dst.write(json.dumps(report, allow_nan=False).encode() + b"\n")
        dst.write(phase.tobytes())
        dst.flush()


if __name__ == "__main__":
    main()
