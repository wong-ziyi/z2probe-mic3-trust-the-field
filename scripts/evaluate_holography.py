#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Off-axis electron holography evaluator for synthetic splits and real/custom stacks.

Supports:
  1. Synthetic validation (`--split validation`, seeds 100..105), unseen test
     (`--split test`, seeds 10000..10005), and custom procedural seeds (`--seeds`).
  2. Real / custom experimental holograms (`--mode real --object ... --reference ...`)
     loading TIFF, DM4, NPZ, or NPY inputs for single-exposure diagnostics or
     repeated-stack sequential stopping, including structured invalid handling for
     missing references, odd dimensions, or nonfinite pixels.

Writes measurements.csv, summary.json, results.json, replay_history.json,
holography_overview.png, per-episode JSONL logs, terminal phase PNGs, and
unclipped numerical float64 phase maps under phase/<policy>_<scene>.npy.
"""
import argparse
import csv
import datetime as dt
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

# Override inherited settings before numeric imports, including in spawn children.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
from scipy import fft
from scipy.stats import chi2
from skimage.restoration import unwrap_phase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mic_agent import holo_3_20_baselines as base
from mic_agent import holo_3_20_core as core
from mic_agent import holo_3_20_eval as ev
from mic_agent import holo_3_20_policies as pol

ALL_ARMS = (
    "always_4",
    "always_16",
    "starter_quality_gate",
    "complex_coherent_bonf",
    "complex_psd_obf",
    "complex_psd_avcs",
    "complex_wiener_matched",
)
DEFAULT_ARMS = ALL_ARMS
ARM_LABELS = {
    "always_4": "Fixed 4 pairs",
    "always_16": "Fixed 16 pairs",
    "starter_quality_gate": "Starter gate",
    "complex_coherent_bonf": "Coherent Bonf.",
    "complex_psd_obf": "O’Brien–Fleming",
    "complex_psd_avcs": "Normal mixture",
    "complex_wiener_matched": "Wiener filter",
}
SPLIT_SCENES = ((2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04))
SPLIT_LABELS = ("2 counts", "5 counts", "15 counts", "50 counts", "No fringes", "Weak fringes")
TASK = "Off-axis holography"
CLI_VERSION = "1.0.3"


def simulate_scene(seed, *, counts=30.0, visibility=0.35, pairs=16, size=128):
    """Official procedural interference + Poisson count model (matches starter law)."""
    if counts <= 0 or not 0.0 <= visibility <= 1.0 or pairs < 1 or size < 32:
        raise ValueError("counts > 0, visibility in [0, 1], pairs >= 1, and size >= 32 required")
    rng = np.random.default_rng(int(seed))
    y, x = np.indices((size, size)) / float(size)
    phase = (0.25 + 0.15 * rng.random()) * np.sin(2 * np.pi * x + rng.uniform(-0.3, 0.3))
    phase = phase + 0.12 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * x)
    bg = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    carrier = 2 * np.pi * 28 * x
    obj = rng.poisson(counts * (1.0 + visibility * np.cos(carrier + bg + phase)), size=(pairs, size, size))
    ref = rng.poisson(counts * (1.0 + visibility * np.cos(carrier + bg)), size=(pairs, size, size))
    return obj.astype(np.float32), ref.astype(np.float32), phase.astype(np.float64)


def scene_inputs(split, custom_seeds, counts, visibility):
    """Return list of (seed, label, obj, ref, truth) tuples."""
    if custom_seeds:
        out = []
        for s in custom_seeds:
            o, r, tr = simulate_scene(s, counts=counts, visibility=visibility, pairs=16, size=128)
            out.append((int(s), f"seed {s}", o, r, tr))
        return out
    start = {"validation": 100, "test": 10000}[split]
    out = []
    for idx, ((lvl, vis), lbl) in enumerate(zip(SPLIT_SCENES, SPLIT_LABELS)):
        seed = start + idx
        if split == "validation":
            o, r, tr = ev.validation(seed)
        else:
            o, r, tr = simulate_scene(seed, counts=lvl, visibility=vis, pairs=16, size=128)
        out.append((seed, lbl, o, r, tr))
    return out


def _eval_scene_worker(args):
    seed, label, obj, ref, truth, arms = args
    records = []
    for arm in arms:
        with ev.channel() as child:
            phase, history = ev.decide(child, arm, obj, ref)
        rec = dict(seed=seed, scene_label=label, **ev.score(arm, phase, history, truth))
        records.append((rec, np.asarray(phase, dtype=np.float64)))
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


def _ci_bounds(est, hw):
    if est is None or hw is None or not (math.isfinite(est) and math.isfinite(hw)):
        return None, None
    return float(est - hw), float(est + hw)


def _summarize_arm(records):
    """Extend ev.summarize with both wrong-accept denominators and interval width."""
    s = ev.summarize(records)
    accepted = [r for r in records if r["decision"] == "accept"]
    widths = [2.0 * r["half_width_rad"] for r in records
              if r.get("half_width_rad") is not None and math.isfinite(r["half_width_rad"])]
    s["wrong_accept_fraction_all"] = s["wrong"] / len(records) if records else None
    s["wrong_accept_fraction_accepted"] = (s["wrong"] / len(accepted)) if accepted else None
    s["mean_full_interval_width_rad"] = float(np.mean(widths)) if widths else None
    p_rmses = [r["phase_rmse_rad"] for r in records if r.get("phase_rmse_rad") is not None]
    g_rmses = [r["gradient_rmse_rad_per_pixel"] for r in records if r.get("gradient_rmse_rad_per_pixel") is not None]
    s["mean_phase_rmse_rad"] = float(np.mean(p_rmses)) if p_rmses else None
    s["mean_gradient_rmse_rad_per_pixel"] = float(np.mean(g_rmses)) if g_rmses else None
    return s


def write_csv(path, rows):
    fields = [
        "scene", "scene_label", "policy", "decision", "reason",
        "estimate_rad", "truth_rad", "scalar_error_rad",
        "half_width_rad", "ci_low_rad", "ci_high_rad",
        "interval_covers_truth", "wrong_accept",
        "phase_rmse_rad", "gradient_rmse_rad_per_pixel",
        "object_frames", "reference_frames", "total_frames",
        "phase_npy",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            lo, hi = _ci_bounds(r.get("estimate_rad"), r.get("half_width_rad"))
            w.writerow({
                "scene": r.get("seed", r.get("scene_id")),
                "scene_label": r.get("scene_label", ""),
                "policy": r["policy"],
                "decision": r["decision"],
                "reason": r.get("reason", ""),
                "estimate_rad": r.get("estimate_rad"),
                "truth_rad": r.get("truth_rad"),
                "scalar_error_rad": r.get("scalar_error_rad"),
                "half_width_rad": r.get("half_width_rad"),
                "ci_low_rad": lo,
                "ci_high_rad": hi,
                "interval_covers_truth": r.get("interval_covers_truth"),
                "wrong_accept": r.get("wrong_accept"),
                "phase_rmse_rad": r.get("phase_rmse_rad"),
                "gradient_rmse_rad_per_pixel": r.get("gradient_rmse_rad_per_pixel"),
                "object_frames": r.get("object_frames"),
                "reference_frames": r.get("reference_frames"),
                "total_frames": r.get("total_frames"),
                "phase_npy": r.get("phase_npy", ""),
            })


def episode(folder, record, phase, split_label):
    """Dashboard logs expose ground truth and errors only in the closing score."""
    from matplotlib.image import imsave

    phase_dir = folder / "phase"
    phase_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{record['policy']}_{record['seed']}"
    npy_rel = f"phase/{stem}.npy"
    if phase is not None:
        np.save(folder / npy_rel, np.asarray(phase, dtype=np.float64))
        record["phase_npy"] = npy_rel
        imsave(folder / f"{stem}_images.png", phase, vmin=-0.6, vmax=0.6, cmap="viridis")
    else:
        record["phase_npy"] = ""

    decision = record["decision"]
    has_truth = record.get("truth_rad") is not None
    ok = (decision == "accept" and not record.get("wrong_accept", False)) if has_truth else (decision == "accept")
    ledger = dict(acquisitions=record["total_frames"])
    fields = ("truth_rad", "scalar_error_rad", "wrong_accept", "interval_covers_truth",
              "phase_rmse_rad", "gradient_rmse_rad_per_pixel", "measurement_error_rad")
    score = dict(success=ok, **{key: record.get(key) for key in fields})
    ident = dict(task=TASK, policy=record["policy"], seed=record["seed"], condition=split_label)
    name = f"{stem}.jsonl"
    log = [dict(kind="header", instrument="simulation" if has_truth else "experimental",
                image="Terminal phase, viridis scale clipped from −0.6 to +0.6 radians (full float64 in phase/*.npy)",
                **ident)]
    for i, look in enumerate(record["history"]):
        log.append(dict(kind="step", step=i, action=look["decision"], acquired=True,
                        params={"pairs": look["object_frames"]}, observation=look,
                        state={"total_frames": look["total_frames"]}, metric=look.get("half_width_rad")))
    log.append(dict(kind="footer", status="ok", reason=record["reason"], ground_truth=score,
                    ledger=ledger, final_metric=record.get("half_width_rad")))
    (folder / name).write_text("".join(map(encode, log)), encoding="utf-8")
    return dict(**ident, log=name, split=split_label, status="ok", success=ok,
                verdict="unresolvable" if decision == "invalid" else "pass" if ok else "fail",
                ledger=ledger, final_metric=record.get("half_width_rad"), hidden=score,
                decision=decision, reason=record["reason"], estimate_rad=record.get("estimate_rad"),
                phase_npy=record["phase_npy"])


def overview(path, rows, scene_labels, arms, subtitle):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    ink, grey, green, rust = "#132c40", "#435f73", "#007669", "#b6471e"
    n_scenes = len(rows)
    n_arms = len(arms)
    fig_w = max(8.5, 2.6 + 1.55 * n_scenes)
    fig_h = max(4.2, 2.0 + 0.62 * n_arms)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.subplots_adjust(left=0.22, bottom=0.22, right=0.97, top=0.77)
    fig.text(0.035, 0.91, "When did the measurement stop?", color=ink, size=18, weight="bold")
    fig.text(0.036, 0.84, subtitle, color=grey, size=11)
    for x, records in enumerate(rows):
        for y, rec in enumerate(records):
            invalid = rec["decision"] == "invalid"
            color = "#e9eff4" if invalid else rust if rec.get("wrong_accept") else green
            ax.add_patch(plt.Rectangle((x - 0.46, y - 0.44), 0.92, 0.88, color=color, lw=0))
            ax.text(x, y, str(rec["total_frames"]), color=grey if invalid else "white", size=13,
                    weight="bold", ha="center", va="center")
    ax.set(xlim=(-0.5, n_scenes - 0.5), ylim=(n_arms - 0.5, -0.5))
    ax.set_xticks(np.arange(n_scenes), scene_labels)
    ax.set_yticks(np.arange(n_arms), [ARM_LABELS.get(a, a) for a in arms])
    ax.tick_params(axis="both", length=0, pad=8, labelsize=10.5, colors=ink)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(color=c, label=t) for c, t in
                       [(green, "Accepted within 0.03 rad"), (rust, "Accepted outside tolerance"),
                        ("#e9eff4", "Refused / invalid")]], loc="upper left", bbox_to_anchor=(0, -0.18),
              ncol=3, frameon=False, fontsize=10.5, labelcolor=ink)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def run_synthetic(folder, *, split="validation", custom_seeds=None, arms=DEFAULT_ARMS,
                  counts=30.0, visibility=0.35, command_str=""):
    scenes = scene_inputs(split, custom_seeds, counts, visibility)
    split_label = "custom" if custom_seeds else split
    tasks = [(s, lbl, o, r, tr, arms) for s, lbl, o, r, tr in scenes]
    n_workers = min(len(tasks), max(1, os.cpu_count() or 1))
    if n_workers == 1:
        streams = [_eval_scene_worker(tasks[0])]
    else:
        with pool(n_workers) as workers:
            streams = workers.map(_eval_scene_worker, tasks)
    rows = [[rec for rec, _ in stream] for stream in streams]
    folder.mkdir(parents=True, exist_ok=True)

    episodes = []
    flat_rows = []
    replay_history = []
    for stream in streams:
        for rec, phase in stream:
            ep = episode(folder, rec, phase, split_label)
            episodes.append(ep)
            flat_rows.append(rec)
            replay_history.append({
                "scene": rec["seed"],
                "scene_label": rec["scene_label"],
                "policy": rec["policy"],
                "decision": rec["decision"],
                "reason": rec["reason"],
                "looks": rec["history"],
            })

    stats = {a: _summarize_arm([r[i] for r in rows]) for i, a in enumerate(arms)}
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    summary = dict(
        version=CLI_VERSION,
        timestamp_utc=ts,
        command=command_str,
        split=split_label,
        n=len(rows),
        arms=stats,
    )
    results = dict(
        meta=dict(
            version=CLI_VERSION,
            timestamp_utc=ts,
            command=command_str,
            criteria="Pass = accepted with absolute contrast error ≤ 0.03 rad. Plotted metric is interval half-width (rad).",
            disclosure={TASK: f"{split_label.capitalize()} synthetic evaluation. Counts include both object and reference frames."},
        ),
        episodes=episodes,
    )
    (folder / "summary.json").write_text(encode(summary), encoding="utf-8")
    (folder / "results.json").write_text(encode(results), encoding="utf-8")
    (folder / "replay_history.json").write_text(encode({"split": split_label, "histories": replay_history}), encoding="utf-8")
    write_csv(folder / "measurements.csv", flat_rows)
    overview(
        folder / "holography_overview.png",
        rows,
        [lbl for _, lbl, _, _, _ in scenes],
        arms,
        f"{len(scenes)} synthetic {split_label} scenes. Each cell shows total object + reference frames.",
    )
    for arm, info in stats.items():
        print(f"{arm:26} {split_label:10} {info['accepted']}/{len(rows)} accepted, "
              f"{info['wrong']} wrong, {info['mean_total_frames']:.2f} mean frames")
    return summary


# --- Real / Custom Experimental Hologram Loader & Evaluator ---

def _load_array(path: Path) -> np.ndarray:
    """Load 2D frame or 3D stack from .tif/.tiff, .npy, .npz, or .dm4."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as data:
            for key in ("objects", "references", "stack", "data", "arr_0"):
                if key in data:
                    arr = data[key]
                    break
            else:
                arr = data[data.files[0]]
    elif suffix in (".tif", ".tiff"):
        try:
            import tifffile
            arr = tifffile.imread(str(path))
        except ImportError:
            from PIL import Image
            with Image.open(path) as im:
                frames = []
                for idx in range(getattr(im, "n_frames", 1)):
                    im.seek(idx)
                    frames.append(np.asarray(im))
                arr = frames[0] if len(frames) == 1 else np.stack(frames, axis=0)
    elif suffix == ".dm4":
        try:
            import dm4
        except ImportError as exc:
            raise RuntimeError("Install optional dependency `pip install -e '.[real]'` to read .dm4 files") from exc
        with dm4.DM4File.open(str(path)) as f:
            images = f.read_directory().named_subdirs["ImageList"].unnamed_subdirs
            best = None
            best_elems = -1
            for image in images:
                node = image.named_subdirs.get("ImageData")
                if node is None or "Dimensions" not in node.named_subdirs or "Data" not in node.named_tags:
                    continue
                dtype_tag = node.named_tags.get("DataType")
                dtype_code = int(f.read_tag_data(dtype_tag)) if dtype_tag is not None else -1
                if dtype_code == 23:  # DM4 packed RGB display thumbnail, not science data
                    continue
                dims = [int(f.read_tag_data(t)) for t in node.named_subdirs["Dimensions"].unnamed_tags]
                if len(dims) < 2 or min(dims[:2]) < 64:
                    continue
                n_elem = int(np.prod(dims))
                if n_elem <= best_elems:
                    continue
                f.hfile.seek(node.named_tags["Data"].data_offset)
                dm4.dm4file._check_tag_verification_str(f.hfile)
                _, code = dm4.dm4file._read_tag_data_info(f.hfile)
                endian = "<" if f.header.little_endian else ">"
                if code == (20, 6, n_elem):
                    raw = np.fromfile(f.hfile, dtype=f"{endian}f4", count=n_elem)
                elif code == (20, 7, n_elem):
                    raw = np.fromfile(f.hfile, dtype=f"{endian}f8", count=n_elem)
                else:
                    raw = np.asarray(f.read_tag_data(node.named_tags["Data"]))
                if raw.size == n_elem:
                    shape = (dims[2], dims[1], dims[0]) if len(dims) == 3 else (dims[1], dims[0])
                    best = raw.reshape(shape)
                    best_elems = n_elem
            if best is None:
                raise ValueError(f"No readable 2D/3D science hologram dataset found in {path}")
            arr = best
    else:
        raise ValueError(f"Unsupported hologram format {suffix!r}; use .tif, .tiff, .dm4, .npz, or .npy")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D frame or 3D stack, got shape {arr.shape}")
    return arr


def _mask_overflow_rows(image: np.ndarray, threshold: float = 1e6):
    """Mask out-of-range readout lines (e.g., Gatan K2 single-precision overflow bands)."""
    bad = np.abs(image) > threshold
    rows = np.flatnonzero(bad.any(axis=1))
    if rows.size == 0:
        return image, [], 0
    cleaned = image.copy()
    valid_rows = np.flatnonzero(~bad.any(axis=1))
    fill = float(np.median(image[valid_rows][::max(1, len(valid_rows) // 32)])) if valid_rows.size else 0.0
    cleaned[rows] = fill
    return cleaned, rows.tolist(), int(bad.sum())


def _safe_carrier(image: np.ndarray, exclusion: int | None = None) -> tuple[int, int]:
    """Dominant right-half-plane FFT carrier safe for both even and odd image dimensions."""
    h, w = image.shape
    excl = exclusion if exclusion is not None else max(10, min(40, min(h, w) // 6))
    amp = np.abs(fft.rfft2(image - np.mean(image)))
    amp[:, 0] = 0.0
    if w % 2 == 0:
        amp[:, -1] = 0.0
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.rfftfreq(w) * w
    amp[np.hypot(ky[:, None], kx[None, :]) <= excl] = 0.0
    i, j = np.unravel_index(int(np.argmax(amp)), amp.shape)
    return (int(round(ky[i])), int(round(kx[j])))


def _safe_aperture(shape: tuple[int, int], radius: float = 8.0, flat: float = 4.0) -> np.ndarray:
    """Cosine-tapered aperture safe for odd or even dimensions (fixes -(h//2) indexing)."""
    h, w = shape
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    d = np.hypot(ky[:, None], kx[None, :])
    return np.where(d <= flat, 1.0, np.where(d < radius, 0.5 * (1.0 + np.cos(np.pi * (d - flat) / (radius - flat))), 0.0))


def _safe_sideband_waves(stack: np.ndarray, carrier: tuple[int, int]) -> np.ndarray:
    """Demodulate linear complex sideband waves safely for arbitrary (even or odd) shape."""
    arr = np.asarray(stack, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    ky, kx = int(carrier[0]), int(carrier[1])
    filt = _safe_aperture(arr.shape[-2:])
    spec = fft.fft2(arr, axes=(-2, -1))
    shifted = np.roll(spec, (-ky, -kx), axis=(-2, -1))
    return fft.ifft2(shifted * filt, axes=(-2, -1))


def _hann_offband_psd(image: np.ndarray, carrier: tuple[int, int], *, windowed: bool) -> float:
    """Estimate mean off-sideband broadband noise power density (raw or unit-RMS Hann)."""
    h, w = image.shape
    frame = image - np.mean(image)
    if windowed:
        win = np.outer(np.hanning(h), np.hanning(w))
        win /= math.sqrt(float(np.mean(win ** 2)))
        frame = frame * win
    p2 = np.abs(fft.fft2(frame)) ** 2 / float(h * w)
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    cy, cx = float(carrier[0]), float(carrier[1])
    d0 = np.hypot(ky[:, None], kx[None, :])
    dp = np.hypot(ky[:, None] - cy, kx[None, :] - cx)
    dm = np.hypot(ky[:, None] + cy, kx[None, :] + cx)
    annulus = (d0 >= 14.0) & (dp >= 12.0) & (dp <= 22.0) & (dm >= 14.0)
    if not np.any(annulus):
        annulus = (d0 >= 10.0) & (dp >= 10.0) & (dm >= 10.0)
    return float(np.median(p2[annulus])) / math.log(2.0)


def run_real(folder, *, obj_path: Path, ref_path: str | None, carrier: tuple[int, int] | None,
             acquisition: str, command_str: str):
    """Evaluate a real or custom experimental hologram pair/stack without synthetic truth."""
    folder.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    obj = _load_array(obj_path)
    obj_stack = obj[None, ...] if obj.ndim == 2 else obj
    n_obj, h, w = obj_stack.shape

    def _finish_invalid(reason: str, extra: dict | None = None):
        rec = dict(
            seed=obj_path.stem,
            scene_label=obj_path.name,
            policy="complex_psd_obf",
            decision="invalid",
            reason=reason,
            estimate_rad=None,
            truth_rad=None,
            scalar_error_rad=None,
            half_width_rad=None,
            interval_covers_truth=None,
            wrong_accept=False,
            phase_rmse_rad=None,
            gradient_rmse_rad_per_pixel=None,
            measurement_error_rad=None,
            object_frames=int(n_obj),
            reference_frames=0,
            total_frames=int(n_obj),
            history=[dict(decision="invalid", reason=reason, object_frames=int(n_obj),
                          reference_frames=0, total_frames=int(n_obj), half_width_rad=None)],
            diagnostics=extra or {},
        )
        ep = episode(folder, rec, None, "real")
        summary = dict(version=CLI_VERSION, timestamp_utc=ts, command=command_str,
                       mode="real", acquisition=acquisition, decision="invalid", reason=reason,
                       diagnostics=extra or {}, record=rec)
        (folder / "summary.json").write_text(encode(summary), encoding="utf-8")
        (folder / "results.json").write_text(encode(dict(meta=dict(version=CLI_VERSION, timestamp_utc=ts, command=command_str), episodes=[ep])), encoding="utf-8")
        (folder / "replay_history.json").write_text(encode({"mode": "real", "histories": [rec["history"]]}), encoding="utf-8")
        write_csv(folder / "measurements.csv", [rec])
        print(f"real {obj_path.name}: decision=invalid reason={reason}")
        return summary

    if not np.isfinite(obj_stack).all():
        return _finish_invalid("nonfinite_object_pixels")

    if ref_path is None or str(ref_path).strip().lower() in ("", "none"):
        o0, rows0, bad0 = _mask_overflow_rows(obj_stack[0])
        c_est = _safe_carrier(o0) if carrier is None else carrier
        return _finish_invalid("missing_reference", {
            "detected_carrier": list(c_est),
            "overflow_rows_masked": rows0,
            "overflow_pixels": bad0,
            "shape": [h, w],
        })

    ref = _load_array(Path(ref_path))
    ref_stack = ref[None, ...] if ref.ndim == 2 else ref
    if not np.isfinite(ref_stack).all():
        return _finish_invalid("nonfinite_reference_pixels")
    if ref_stack.shape[-2:] != (h, w):
        return _finish_invalid("shape_mismatch", {"object_shape": [h, w], "reference_shape": list(ref_stack.shape[-2:])})

    # Overflow masking per frame
    o_clean, o_rows, o_bad = [], 0, 0
    for fr in obj_stack:
        cfr, rws, bd = _mask_overflow_rows(fr)
        o_clean.append(cfr)
        o_rows += len(rws)
        o_bad += bd
    r_clean, r_rows, r_bad = [], 0, 0
    for fr in ref_stack:
        cfr, rws, bd = _mask_overflow_rows(fr)
        r_clean.append(cfr)
        r_rows += len(rws)
        r_bad += bd
    obj_arr = np.stack(o_clean, axis=0)
    ref_arr = np.stack(r_clean, axis=0)

    c_hint = carrier if carrier is not None else _safe_carrier(ref_arr[0])
    if not core.carrier_valid((h, w), c_hint):
        return _finish_invalid("invalid_carrier_geometry", {"carrier": list(c_hint), "shape": [h, w]})

    n_pairs = min(len(obj_arr), len(ref_arr))
    mode_eff = acquisition
    if mode_eff == "auto":
        mode_eff = "single-exposure" if n_pairs < 4 else "sequential"

    if mode_eff == "single-exposure":
        # Single-exposure diagnostic (never claim sequential confidence bounds)
        ow = _safe_sideband_waves(obj_arr[:1], c_hint)[0]
        rw = _safe_sideband_waves(ref_arr[:1], c_hint)[0]
        prod = ow * rw.conj()
        phase_map = unwrap_phase(np.angle(prod), rng=0)
        est = float(base.contrast(phase_map))
        res_cnt = int(core.residues(np.angle(prod)))
        inner = phase_map[8:-8, 8:-8] if min(h, w) > 24 else phase_map
        emp_sd = float(np.std(inner))
        filt = _safe_aperture((h, w))
        filt_bw = float(np.sum(filt ** 2) / (h * w))
        sig_amp = max(float(np.mean(np.abs(ow))), 1e-12)
        ref_amp = max(float(np.mean(np.abs(rw))), 1e-12)
        psd_raw_o = _hann_offband_psd(obj_arr[0], c_hint, windowed=False)
        psd_raw_r = _hann_offband_psd(ref_arr[0], c_hint, windowed=False)
        psd_hann_o = _hann_offband_psd(obj_arr[0], c_hint, windowed=True)
        psd_hann_r = _hann_offband_psd(ref_arr[0], c_hint, windowed=True)
        raw_sd_pred = math.sqrt(0.5 * filt_bw * (psd_raw_o / sig_amp ** 2 + psd_raw_r / ref_amp ** 2))
        hann_sd_pred = math.sqrt(0.5 * filt_bw * (psd_hann_o / sig_amp ** 2 + psd_hann_r / ref_amp ** 2))
        decision = "invalid" if res_cnt > 0 else "diagnostic_only"
        reason = "phase_residues" if res_cnt > 0 else "single_exposure_diagnostic_only"
        rec = dict(
            seed=obj_path.stem,
            scene_label=obj_path.name,
            policy="single_exposure_diagnostic",
            decision=decision,
            reason=reason,
            estimate_rad=est,
            truth_rad=None,
            scalar_error_rad=None,
            half_width_rad=None,
            interval_covers_truth=None,
            wrong_accept=False,
            phase_rmse_rad=None,
            gradient_rmse_rad_per_pixel=None,
            measurement_error_rad=None,
            object_frames=1,
            reference_frames=1,
            total_frames=2,
            history=[dict(decision=decision, reason=reason, object_frames=1, reference_frames=1,
                          total_frames=2, estimate_rad=est, half_width_rad=None, residues=res_cnt)],
            diagnostics=dict(
                sequential_stopping_applicable=False,
                carrier=list(c_hint),
                residues=res_cnt,
                empirical_phase_sd_rad=emp_sd,
                raw_psd_sd_prediction_rad=raw_sd_pred,
                hann_psd_sd_prediction_rad=hann_sd_pred,
                overflow_rows_masked=o_rows + r_rows,
                overflow_pixels=o_bad + r_bad,
            ),
        )
        ep = episode(folder, rec, phase_map, "real_single_exposure")
        summary = dict(version=CLI_VERSION, timestamp_utc=ts, command=command_str,
                       mode="real", acquisition="single-exposure", decision=decision, reason=reason,
                       estimate_rad=est, diagnostics=rec["diagnostics"], record=rec)
        (folder / "summary.json").write_text(encode(summary), encoding="utf-8")
        (folder / "results.json").write_text(encode(dict(meta=dict(version=CLI_VERSION, timestamp_utc=ts, command=command_str), episodes=[ep])), encoding="utf-8")
        (folder / "replay_history.json").write_text(encode({"mode": "real", "acquisition": "single-exposure", "histories": [rec["history"]]}), encoding="utf-8")
        write_csv(folder / "measurements.csv", [rec])
        print(f"real single-exposure {obj_path.name}: est={est:.5f} rad, emp_sd={emp_sd:.5f}, "
              f"raw_psd={raw_sd_pred:.5f}, hann_psd={hann_sd_pred:.5f}, residues={res_cnt}")
        return summary

    # Sequential multi-pair stack evaluation (looks at available even prefixes up to 16)
    looks = [n for n in (4, 8, 16) if n <= n_pairs]
    if not looks:
        n_even = (n_pairs // 2) * 2
        if n_even < 2:
            return _finish_invalid("insufficient_pairs_for_sequential", {"pairs": n_pairs})
        looks = [n_even]

    history = []
    final_phase = None
    for n in looks:
        o_sub, r_sub = obj_arr[:n], ref_arr[:n]
        ow = _safe_sideband_waves(o_sub, c_hint)
        rw = _safe_sideband_waves(r_sub, c_hint)
        om, rm = ow.mean(axis=0), rw.mean(axis=0)
        prod = om * rm.conj()
        res_cnt = int(core.residues(np.angle(prod)))
        phase_map = unwrap_phase(np.angle(prod), rng=0)
        est = float(base.contrast(phase_map))
        # Leave-one-pair-out jackknife variance on right-minus-left contrast
        wmask = core.mask((h, w))
        denom_o = np.maximum(np.abs(om) ** 2, 1e-18)
        denom_r = np.maximum(np.abs(rm) ** 2, 1e-18)
        u_o = np.sum(wmask * np.imag(ow * om.conj()) / denom_o, axis=(-2, -1))
        u_r = np.sum(wmask * np.imag(rw * rm.conj()) / denom_r, axis=(-2, -1))
        u_pair = u_o - u_r
        v_jk = float(np.var(u_pair, ddof=1) / n)
        # Hann-windowed off-sideband PSD variance proxy
        filt = _safe_aperture((h, w))
        k_o = fft.ifft2(fft.fft2(wmask * np.conj(om) / denom_o) * np.conj(filt))
        k_r = fft.ifft2(fft.fft2(wmask * np.conj(rm) / denom_r) * np.conj(filt))
        psd_o = float(np.mean([_hann_offband_psd(fr, c_hint, windowed=True) for fr in o_sub]))
        psd_r = float(np.mean([_hann_offband_psd(fr, c_hint, windowed=True) for fr in r_sub]))
        v_psd = float((0.5 * psd_o * np.sum(np.abs(k_o) ** 2) + 0.5 * psd_r * np.sum(np.abs(k_r) ** 2)) / n)
        r_over = float(v_jk / max(v_psd, 1e-18))
        z_crit = pol.OBF.get(n, 1.9793718757517902)
        hw = float(z_crit * math.sqrt(max(v_psd, v_jk)))

        if res_cnt > 0:
            dec, rsn = "invalid", "phase_residues"
        elif r_over > float(chi2.ppf(0.999, n - 1) / (n - 1)):
            dec, rsn = "invalid", "overdispersion"
        elif hw <= 0.03:
            dec, rsn = "accept", "tolerance_met"
        elif n == looks[-1]:
            dec, rsn = "invalid", "precision_budget_exhausted"
        else:
            dec, rsn = "acquire_more", "above_tolerance"

        look_rec = dict(
            object_frames=int(n), reference_frames=int(n), total_frames=int(2 * n),
            estimate_rad=est, half_width_rad=hw, v_psd=v_psd, v_jk=v_jk,
            R_over=r_over, residues=res_cnt, decision=dec, reason=rsn,
        )
        history.append(look_rec)
        final_phase = phase_map
        if dec != "acquire_more":
            break

    last = history[-1]
    rec = dict(
        seed=obj_path.stem,
        scene_label=obj_path.name,
        policy="complex_psd_obf",
        decision=last["decision"],
        reason=last["reason"],
        estimate_rad=last["estimate_rad"],
        truth_rad=None,
        scalar_error_rad=None,
        half_width_rad=last["half_width_rad"],
        interval_covers_truth=None,
        wrong_accept=False,
        phase_rmse_rad=None,
        gradient_rmse_rad_per_pixel=None,
        measurement_error_rad=None,
        object_frames=last["object_frames"],
        reference_frames=last["reference_frames"],
        total_frames=last["total_frames"],
        history=history,
        diagnostics=dict(
            sequential_stopping_applicable=True,
            carrier=list(c_hint),
            overflow_rows_masked=o_rows + r_rows,
            overflow_pixels=o_bad + r_bad,
        ),
    )
    ep = episode(folder, rec, final_phase, "real_sequential")
    summary = dict(version=CLI_VERSION, timestamp_utc=ts, command=command_str,
                   mode="real", acquisition="sequential", decision=rec["decision"],
                   reason=rec["reason"], estimate_rad=rec["estimate_rad"],
                   half_width_rad=rec["half_width_rad"], diagnostics=rec["diagnostics"], record=rec)
    (folder / "summary.json").write_text(encode(summary), encoding="utf-8")
    (folder / "results.json").write_text(encode(dict(meta=dict(version=CLI_VERSION, timestamp_utc=ts, command=command_str), episodes=[ep])), encoding="utf-8")
    (folder / "replay_history.json").write_text(encode({"mode": "real", "acquisition": "sequential", "histories": [history]}), encoding="utf-8")
    write_csv(folder / "measurements.csv", [rec])
    print(f"real sequential {obj_path.name}: decision={rec['decision']} ({rec['reason']}), "
          f"est={rec['estimate_rad']:.5f} ± {rec['half_width_rad']:.5f} rad ({rec['total_frames']} frames)")
    return summary


def _parse_arms(spec: str) -> tuple[str, ...]:
    if spec in ("all", "default"):
        return ALL_ARMS
    chosen = tuple(a.strip() for a in spec.split(",") if a.strip())
    bad = [a for a in chosen if a not in ALL_ARMS]
    if bad:
        raise SystemExit(f"Unknown arm(s): {bad}; valid choices: {', '.join(ALL_ARMS)}")
    return chosen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("synthetic", "real"), default="synthetic")
    ap.add_argument("--split", choices=("validation", "test"), default="validation",
                    help="Official synthetic split: validation (100..105) or test (10000..10005)")
    ap.add_argument("--seed", type=int, default=0,
                    help="0 selects the chosen --split; any non-zero integer evaluates that custom synthetic seed")
    ap.add_argument("--seeds", type=str, default=None,
                    help="Comma-separated list of custom synthetic seeds (e.g., 42,43)")
    ap.add_argument("--counts", type=float, default=30.0, help="Mean counts/pixel for custom synthetic seeds")
    ap.add_argument("--visibility", type=float, default=0.35, help="Fringe visibility for custom synthetic seeds")
    ap.add_argument("--arms", type=str, default="all",
                    help="'all' (all 7 strategies) or comma-separated strategy names")
    ap.add_argument("--object", dest="obj_path", type=Path, default=None,
                    help="Object hologram .tif/.dm4/.npz/.npy (required for --mode real)")
    ap.add_argument("--reference", dest="ref_path", type=str, default=None,
                    help="Reference hologram path, or 'none' to trigger explicit unreferenced invalid status")
    ap.add_argument("--carrier", nargs=2, type=int, default=None, metavar=("KY", "KX"),
                    help="Optional carrier bin offset (auto-detected if omitted in --mode real)")
    ap.add_argument("--acquisition", choices=("auto", "single-exposure", "sequential"), default="auto",
                    help="Experimental acquisition mode (auto infers single-exposure for <4 pairs)")
    ap.add_argument("--out", type=Path, default=Path("runs/replay"))
    args = ap.parse_args(argv)
    cmd_str = "python scripts/evaluate_holography.py " + " ".join(sys.argv[1:] if argv is None else argv)

    if args.mode == "real":
        if args.obj_path is None:
            ap.error("--mode real requires --object PATH")
        run_real(
            args.out,
            obj_path=args.obj_path,
            ref_path=args.ref_path,
            carrier=tuple(args.carrier) if args.carrier is not None else None,
            acquisition=args.acquisition,
            command_str=cmd_str,
        )
        return 0

    custom_seeds = None
    if args.seeds:
        custom_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    elif args.seed != 0:
        custom_seeds = [int(args.seed)]

    run_synthetic(
        args.out,
        split=args.split,
        custom_seeds=custom_seeds,
        arms=_parse_arms(args.arms),
        counts=args.counts,
        visibility=args.visibility,
        command_str=cmd_str,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
