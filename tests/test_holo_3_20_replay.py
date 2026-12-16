"""Smoke-test an offline replay tree without benchmark generators or data dependencies."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mic_agent.review_dashboard import build_dashboard

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/evaluate_holography.py"


def test_standalone_cli_and_dashboard(tmp_path):
    src = tmp_path / "src/mic_agent"
    src.mkdir(parents=True)
    for name in ("eval", "baselines", "policies", "core", "worker", "denoise"):
        shutil.copy(ROOT/f"src/mic_agent/holo_3_20_{name}.py", src)
    (src/"__init__.py").write_text("")
    copy = tmp_path / "scripts/evaluate_holography.py"
    copy.parent.mkdir()
    shutil.copy(SCRIPT, copy)
    command = [sys.executable, "-I", "-B", str(copy), "--mode", "synthetic"]
    out = tmp_path / "runs/replay"
    bad = subprocess.run(command+["--seed", "1"], cwd=tmp_path, capture_output=True)
    assert bad.returncode == 2 and not out.exists()
    subprocess.run(command+["--seed", "0", "--out", "runs/replay"], cwd=tmp_path,
                   check=True, timeout=90)
    assert (out/"holography_overview.png").read_bytes().startswith(b"\x89PNG")
    summary = json.loads((out/"summary.json").read_bytes())
    expected = {"always_4": (6, 3, 8), "always_16": (6, 3, 32),
                "starter_quality_gate": (1, 0, 128/6), "complex_psd_obf": (2, 0, 128/6),
                "complex_wiener_matched": (2, 0, 128/6)}
    assert summary["arms"].keys() == expected.keys()
    for arm, stats in summary["arms"].items():
        assert (stats["accepted"], stats["wrong"], stats["mean_total_frames"]) == expected[arm]
    payload = build_dashboard(out, out/"dashboard.html")
    assert not payload["notes"] and len(payload["groups"]) == 5
    assert payload["kpis"]["episodes"] == payload["kpis"]["loaded"] == 30
    assert {ep["seed"] for ep in payload["episodes"]} == set(range(100, 106))
    for ep in payload["episodes"]:
        assert ep["assets"]["images"] is not None
        assert "truth_rad" not in json.dumps([ep["header"], ep["steps"]])
        assert "truth_rad" in ep["footer"]["ground_truth"]
        assert ep["acquisitions"] == ep["steps"][-1]["state"]["total_frames"]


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
