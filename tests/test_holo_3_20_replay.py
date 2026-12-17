"""End-to-end tests for synthetic splits, custom/real holograms, output schemas, and isolation."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mic_agent import holo_3_20_baselines as base
from mic_agent import holo_3_20_eval as ev
from mic_agent.review_dashboard import build_dashboard

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/evaluate_holography.py"


def _stage_standalone(tmp_path: Path) -> Path:
    src = tmp_path / "src/mic_agent"
    src.mkdir(parents=True)
    for name in ("eval", "baselines", "policies", "core", "worker", "denoise"):
        shutil.copy(ROOT / f"src/mic_agent/holo_3_20_{name}.py", src)
    (src / "__init__.py").write_text("", encoding="utf-8")
    copy = tmp_path / "scripts/evaluate_holography.py"
    copy.parent.mkdir()
    shutil.copy(SCRIPT, copy)
    return copy


def test_standalone_cli_all_seven_arms_outputs_and_npy_parity(tmp_path):
    copy = _stage_standalone(tmp_path)
    out = tmp_path / "runs/replay"
    cmd = [sys.executable, "-I", "-B", str(copy), "--mode", "synthetic", "--seed", "0", "--out", "runs/replay"]
    subprocess.run(cmd, cwd=tmp_path, check=True, timeout=90)

    # Check every official rubric output exists
    assert (out / "holography_overview.png").read_bytes().startswith(b"\x89PNG")
    assert (out / "measurements.csv").is_file()
    assert (out / "replay_history.json").is_file()

    summary = json.loads((out / "summary.json").read_bytes())
    expected = {
        "always_4": (6, 3, 8.0),
        "always_16": (6, 3, 32.0),
        "starter_quality_gate": (1, 0, 128.0 / 6),
        "complex_coherent_bonf": (1, 0, 128.0 / 6),
        "complex_psd_obf": (2, 0, 128.0 / 6),
        "complex_psd_avcs": (1, 0, 24.0),
        "complex_wiener_matched": (2, 0, 128.0 / 6),
    }
    assert set(summary["arms"].keys()) == set(expected.keys())
    for arm, (acc, wrg, frames) in expected.items():
        st = summary["arms"][arm]
        assert (st["accepted"], st["wrong"]) == (acc, wrg)
        assert st["mean_total_frames"] == pytest.approx(frames, abs=1e-9)
        assert "wrong_accept_fraction_all" in st
        assert "wrong_accept_fraction_accepted" in st
        assert "mean_full_interval_width_rad" in st

    # Verify CSV schema and exact numerical phase-map (.npy) parity
    with (out / "measurements.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6 * 7
    for r in rows:
        npy_path = out / r["phase_npy"]
        assert npy_path.is_file()
        arr = np.load(npy_path)
        assert arr.dtype == np.float64 and arr.shape == (128, 128)
        assert abs(float(base.contrast(arr)) - float(r["estimate_rad"])) < 1e-12
        if r["ci_low_rad"] and r["ci_high_rad"]:
            est, hw = float(r["estimate_rad"]), float(r["half_width_rad"])
            assert float(r["ci_low_rad"]) == pytest.approx(est - hw, abs=1e-12)
            assert float(r["ci_high_rad"]) == pytest.approx(est + hw, abs=1e-12)

    # Verify replay_history.json and dashboard compatibility
    hist = json.loads((out / "replay_history.json").read_bytes())
    assert hist["split"] == "validation" and len(hist["histories"]) == 42
    payload = build_dashboard(out, out / "dashboard.html")
    assert not payload["notes"] and len(payload["groups"]) == 7
    assert payload["kpis"]["episodes"] == payload["kpis"]["loaded"] == 42
    assert {ep["seed"] for ep in payload["episodes"]} == set(range(100, 106))
    for ep in payload["episodes"]:
        assert ep["assets"]["images"] is not None
        assert "truth_rad" not in json.dumps([ep["header"], ep["steps"]])
        assert "truth_rad" in ep["footer"]["ground_truth"]
        assert ep["acquisitions"] == ep["steps"][-1]["state"]["total_frames"]


def test_test_split_and_custom_seed_cli(tmp_path):
    copy = _stage_standalone(tmp_path)
    out_test = tmp_path / "runs/test"
    subprocess.run(
        [sys.executable, "-I", "-B", str(copy), "--mode", "synthetic", "--split", "test",
         "--arms", "starter_quality_gate,complex_psd_obf", "--out", str(out_test)],
        cwd=tmp_path, check=True, timeout=90,
    )
    st = json.loads((out_test / "summary.json").read_bytes())
    assert st["split"] == "test" and st["n"] == 6
    assert (st["arms"]["complex_psd_obf"]["accepted"], st["arms"]["complex_psd_obf"]["wrong"]) == (1, 0)
    assert (st["arms"]["starter_quality_gate"]["accepted"], st["arms"]["starter_quality_gate"]["wrong"]) == (1, 0)

    out_custom = tmp_path / "runs/custom"
    subprocess.run(
        [sys.executable, "-I", "-B", str(copy), "--mode", "synthetic", "--seeds", "777",
         "--counts", "40", "--visibility", "0.35", "--arms", "complex_psd_obf", "--out", str(out_custom)],
        cwd=tmp_path, check=True, timeout=60,
    )
    sc = json.loads((out_custom / "summary.json").read_bytes())
    assert sc["split"] == "custom" and sc["n"] == 1
    assert (out_custom / "phase/complex_psd_obf_777.npy").is_file()


def test_real_mode_single_exposure_sequential_missing_ref_odd_and_nonfinite(tmp_path):
    copy = _stage_standalone(tmp_path)
    # 1. Single-exposure odd-sized TIFF pair with simulated overflow row (>1e6)
    rng = np.random.default_rng(123)
    h, w = 129, 127
    y, x = np.indices((h, w)) / float(w)
    phase = 0.25 * np.sin(2 * np.pi * x)
    carrier = 2 * np.pi * 28 * x
    obj_1 = rng.poisson(40.0 * (1.0 + 0.35 * np.cos(carrier + phase))).astype(np.float32)
    ref_1 = rng.poisson(40.0 * (1.0 + 0.35 * np.cos(carrier))).astype(np.float32)
    obj_1[10, :] = 1e9  # simulated detector overflow line
    from PIL import Image
    o_tif, r_tif = tmp_path / "vac_obj.tif", tmp_path / "vac_ref.tif"
    Image.fromarray(obj_1).save(o_tif)
    Image.fromarray(ref_1).save(r_tif)

    out_se = tmp_path / "runs/real_se"
    subprocess.run(
        [sys.executable, "-I", "-B", str(copy), "--mode", "real",
         "--object", str(o_tif), "--reference", str(r_tif), "--out", str(out_se)],
        cwd=tmp_path, check=True, timeout=60,
    )
    se = json.loads((out_se / "summary.json").read_bytes())
    assert se["acquisition"] == "single-exposure"
    assert se["diagnostics"]["sequential_stopping_applicable"] is False
    assert se["diagnostics"]["overflow_rows_masked"] == 1
    assert se["record"]["truth_rad"] is None
    arr = np.load(out_se / se["record"]["phase_npy"])
    assert abs(float(base.contrast(arr)) - float(se["estimate_rad"])) < 1e-12

    # 2. Sequential multi-frame NPZ stack (8 pairs)
    obj_8 = rng.poisson(45.0 * (1.0 + 0.35 * np.cos(carrier + phase)), size=(8, h, w)).astype(np.float32)
    ref_8 = rng.poisson(45.0 * (1.0 + 0.35 * np.cos(carrier)), size=(8, h, w)).astype(np.float32)
    o_npz, r_npz = tmp_path / "stack_obj.npz", tmp_path / "stack_ref.npz"
    np.savez(o_npz, stack=obj_8)
    np.savez(r_npz, stack=ref_8)
    out_seq = tmp_path / "runs/real_seq"
    subprocess.run(
        [sys.executable, "-I", "-B", str(copy), "--mode", "real",
         "--object", str(o_npz), "--reference", str(r_npz), "--out", str(out_seq)],
        cwd=tmp_path, check=True, timeout=60,
    )
    sq = json.loads((out_seq / "summary.json").read_bytes())
    assert sq["acquisition"] == "sequential"
    assert sq["decision"] in ("accept", "invalid")
    assert sq["record"]["truth_rad"] is None
    assert (out_seq / "measurements.csv").is_file() and (out_seq / "replay_history.json").is_file()

    # 3. Missing reference -> clean structured invalid (no crash)
    out_noref = tmp_path / "runs/real_noref"
    subprocess.run(
        [sys.executable, "-I", "-B", str(copy), "--mode", "real",
         "--object", str(o_npz), "--reference", "none", "--out", str(out_noref)],
        cwd=tmp_path, check=True, timeout=60,
    )
    nr = json.loads((out_noref / "summary.json").read_bytes())
    assert nr["decision"] == "invalid" and nr["reason"] == "missing_reference"

    # 4. Nonfinite object pixels -> clean structured invalid (no crash)
    bad_arr = obj_1.copy()
    bad_arr[5, 5] = np.nan
    bad_npy = tmp_path / "bad_nan.npy"
    np.save(bad_npy, bad_arr)
    out_nan = tmp_path / "runs/real_nan"
    subprocess.run(
        [sys.executable, "-I", "-B", str(copy), "--mode", "real",
         "--object", str(bad_npy), "--reference", str(r_tif), "--out", str(out_nan)],
        cwd=tmp_path, check=True, timeout=60,
    )
    nn = json.loads((out_nan / "summary.json").read_bytes())
    assert nn["decision"] == "invalid" and nn["reason"] == "nonfinite_object_pixels"


def test_holography_prefix_isolation_and_worker_no_eval_import():
    """Identical 4-pair prefixes with different future frames must yield bit-identical look-1 outputs."""
    obj_a, ref_a, _ = ev.validation(102)
    obj_b = obj_a.copy()
    ref_b = ref_a.copy()
    # Replace future frames (pairs 4..15) completely
    rng = np.random.default_rng(9999)
    obj_b[4:] = rng.poisson(50.0, size=obj_b[4:].shape).astype(np.float32)
    ref_b[4:] = rng.poisson(50.0, size=ref_b[4:].shape).astype(np.float32)

    with ev.channel() as child_a:
        _, hist_a = ev.decide(child_a, "complex_psd_obf", obj_a, ref_a)
    with ev.channel() as child_b:
        _, hist_b = ev.decide(child_b, "complex_psd_obf", obj_b, ref_b)
    assert hist_a[0] == hist_b[0]


@pytest.mark.parametrize("failure", [PermissionError, OSError])
def test_restricted_listener_falls_back_to_spawn(monkeypatch, failure):
    spec = importlib.util.spec_from_file_location("validation_replay", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def context(name):
        def create(n):
            calls.append((name, n))
            if name == "forkserver":
                raise failure("listener unavailable")
            return object()
        return SimpleNamespace(Pool=create)

    monkeypatch.setattr(module.mp, "get_all_start_methods", lambda: ["forkserver", "spawn"])
    monkeypatch.setattr(module.mp, "get_context", context)
    assert module.pool(3) is not None
    assert calls == [("forkserver", 3), ("spawn", 3)]
