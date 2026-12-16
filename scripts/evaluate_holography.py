#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline six-scene off-axis holography replay. Seed selector 0 denotes the validation suite."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

# Override inherited settings before any numeric imports, including in spawn children.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mic_agent import holo_3_20_eval as ev

ARMS = (*ev.CONTROLS, "complex_psd_obf", "complex_wiener_matched")
LABELS = ("Fixed 4 pairs", "Fixed 16 pairs", "Starter gate", "O’Brien–Fleming", "Wiener filter")
TASK = "Off-axis holography"


def scene(seed):
    obj, ref, truth = ev.validation(seed)
    records = []
    for arm in ARMS:
        with ev.channel() as child:
            phase, history = ev.decide(child, arm, obj, ref)
        records.append((dict(seed=seed, **ev.score(arm, phase, history, truth)), phase))
    return records


def pool(workers):
    """Some sandboxes permit spawn but disallow the forkserver listener."""
    if "forkserver" in mp.get_all_start_methods():
        try:
            return mp.get_context("forkserver").Pool(workers)
        except (PermissionError, OSError):
            pass
    return mp.get_context("spawn").Pool(workers)


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"


def episode(folder, record, phase):
    """Dashboard logs expose the target and errors only in the closing score."""
    from matplotlib.image import imsave
    decision = record["decision"]
    ok = decision == "accept" and not record["wrong_accept"]
    ledger = dict(acquisitions=record["total_frames"])
    fields = ("truth_rad", "scalar_error_rad", "wrong_accept", "interval_covers_truth",
              "phase_rmse_rad", "gradient_rmse_rad_per_pixel", "measurement_error_rad")
    score = dict(success=ok, **{key: record[key] for key in fields})
    ident = dict(task=TASK, policy=record["policy"], seed=record["seed"], condition="synthetic")
    name = f"{record['policy']}_{record['seed']}.jsonl"
    log = [dict(kind="header", instrument="simulation",
                image="Terminal phase, viridis scale clipped from −0.6 to +0.6 radians", **ident)]
    for i, look in enumerate(record["history"]):
        log.append(dict(kind="step", step=i, action=look["decision"], acquired=True,
                        params={"pairs": look["object_frames"]}, observation=look,
                        state={"total_frames": look["total_frames"]}, metric=look["half_width_rad"]))
    log.append(dict(kind="footer", status="ok", reason=record["reason"], ground_truth=score,
                    ledger=ledger, final_metric=record["half_width_rad"]))
    (folder/name).write_text("".join(map(encode, log)), encoding="utf-8")
    imsave(folder / (Path(name).stem + "_images.png"), phase, vmin=-.6, vmax=.6, cmap="viridis")
    return dict(**ident, log=name, split="validation", status="ok", success=ok,
                verdict="unresolvable" if decision == "invalid" else "pass" if ok else "fail",
                ledger=ledger, final_metric=record["half_width_rad"], hidden=score,
                decision=decision, reason=record["reason"], estimate_rad=record["estimate_rad"])


def overview(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np

    ink, grey, green, rust = "#132c40", "#435f73", "#007669", "#b6471e"
    fig, ax = plt.subplots(figsize=(11.8, 5.4))
    fig.subplots_adjust(left=.19, bottom=.23, right=.97, top=.76)
    fig.text(.035, .91, "When did the measurement stop?", color=ink, size=20, weight="bold")
    fig.text(.036, .838, "Six synthetic validation scenes. Each cell gives the total number of object and reference frames.",
             color=grey, size=12)
    for x, records in enumerate(rows):
        for y, rec in enumerate(records):
            invalid = rec["decision"] == "invalid"
            color = "#e9eff4" if invalid else rust if rec["wrong_accept"] else green
            ax.add_patch(plt.Rectangle((x-.483, y-.456), .966, .912, color=color, lw=0))
            ax.text(x, y, str(rec["total_frames"]), color=grey if invalid else "white", size=15,
                    weight="bold", ha="center", va="center")
    ax.set(xlim=(-.5, 5.5), ylim=(4.5, -.5))
    ax.set_xticks(np.arange(6), ["2 counts", "5 counts", "15 counts", "50 counts", "No fringes", "Weak fringes"])
    ax.set_yticks(np.arange(5), LABELS)
    ax.tick_params(axis="both", length=0, pad=9, labelsize=11, colors=ink)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(color=c, label=t) for c, t in
                       [(green, "Accepted within 0.03 rad"), (rust, "Accepted outside tolerance"),
                        ("#e9eff4", "Refused")]], loc="upper left", bbox_to_anchor=(0, -.2),
              ncol=3, frameon=False, fontsize=11, labelcolor=ink)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def run(folder):
    seeds = range(100, 106)
    with pool(len(seeds)) as workers:
        streams = workers.map(scene, seeds)
    rows = [[record for record, _ in stream] for stream in streams]
    folder.mkdir(parents=True, exist_ok=True)
    stats = {a: ev.summarize([r[i] for r in rows]) for i, a in enumerate(ARMS)}
    summary = dict(split="validation", n=len(rows), arms=stats)
    results = dict(meta=dict(command="python scripts/evaluate_holography.py --mode synthetic --seed 0",
                             frozen_criteria="Pass = accepted with absolute contrast error ≤ 0.03 rad. "
                                             "The plotted metric is interval half-width in radians.",
                             disclosure={TASK: "Development replay only. Counts include both frames of each pair."}),
                   episodes=[episode(folder, r, phase) for stream in streams for r, phase in stream])
    (folder/"summary.json").write_text(encode(summary), encoding="utf-8")
    (folder/"results.json").write_text(encode(results), encoding="utf-8")
    overview(folder/"holography_overview.png", rows)
    for arm, info in stats.items():
        print(f"{arm:26} validation {info['accepted']}/6 accepted, {info['wrong']} wrong, "
              f"{info['mean_total_frames']:.2f} mean frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("synthetic",), default="synthetic")
    ap.add_argument("--seed", type=int, choices=(0,), default=0, help="0 selects the six validation scenes")
    ap.add_argument("--out", type=Path, default=Path("runs/replay"))
    run(ap.parse_args().out)


if __name__ == "__main__":
    main()
