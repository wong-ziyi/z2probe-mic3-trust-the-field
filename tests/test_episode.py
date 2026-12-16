from mic_agent.tasks import ToyAutofocusTask, STEMAutofocusTask
from mic_agent.policies import HillClimbPolicy
from mic_agent.episode import run_episode
from mic_agent.log import read_log
import importlib.util
import pytest

# The STEM twin needs the optional DTMicroscope stack (pip install -e ".[twins]" plus DTMicroscope, see README);
# a core install (".[test]") skips these tests instead of failing them.
_DTM_STACK = ('DTMicroscope', 'pyTEMlib', 'ase')
requires_dtm = pytest.mark.skipif(any(importlib.util.find_spec(m) is None for m in _DTM_STACK),
                                  reason='optional DTMicroscope STEM stack not installed')


def test_toy_episode(tmp_path):
    r = run_episode(ToyAutofocusTask(),HillClimbPolicy(),0,tmp_path,60)
    assert r.log_path.exists() and r.plot_path.exists()
    assert r.log_path.with_name(r.log_path.stem+'_images.png').exists()
    assert r.final_metric > r.metrics[0]
    rows = read_log(r.log_path)
    assert rows[0]['kind']=='header' and rows[-1]['kind']=='footer'
    assert all('residual' not in x.get('state',{}) for x in rows)


@requires_dtm
@pytest.mark.parametrize('seed', [0, 2, 5])
def test_stem_converges(tmp_path, seed):
    """Baseline reaches a probe within 1.3x of the corrected probe (20/20 of seeds 0-19 at time of writing)."""
    r = run_episode(STEMAutofocusTask(max_steps=150), HillClimbPolicy(), seed, tmp_path, 150)
    assert r.ground_truth['radius_ratio'] <= 1.3, r.ground_truth
    assert r.ground_truth['success']


@requires_dtm
def test_stem_seed1_escapes_line_focus(tmp_path):
    """Regression: with the all-direction ('sum') metric seed 1 ended on an astigmatic line focus
    (|C10| ~ |C12| ~ 8.6 nm, radius 2.27x, striped image) at its best metric. The isotropic metric must not."""
    r = run_episode(STEMAutofocusTask(max_steps=150), HillClimbPolicy(), 1, tmp_path, 150)
    g = r.ground_truth
    assert g['success'] and g['abs_C12_nm'] < 2 and g['abs_C10_nm'] < 2, g
    assert r.final_metric >= r.metrics[0]


def test_footer_written_when_policy_crashes(tmp_path):
    from mic_agent.policies.base import Policy

    class Crashing(Policy):
        name = 'crashing'
        def reset(self, task, tools, first_obs): pass
        def next_action(self, obs, history):
            raise RuntimeError('boom')

    with pytest.raises(RuntimeError):
        run_episode(ToyAutofocusTask(), Crashing(), 0, tmp_path, 5)
    rows = read_log(next(tmp_path.glob('*.jsonl')))
    assert rows[-1]['kind'] == 'footer' and rows[-1]['status'] == 'error' and 'boom' in rows[-1]['error']


# The optional DTMicroscope stack imports pyplot (and a Tk backend) as a side effect when the evaluator probes it
# with importlib.util.find_spec; the toy twin never needs it. Hiding it shows what *this* code imports.
BLOCK_DTM = 'for _m in ("DTMicroscope", "pyTEMlib", "sidpy"):\n    sys.modules[_m] = None\n'


# ---------------------------------------------------------------- opt-in per-step frames (save_step_frames)
def test_step_frames_are_off_by_default(tmp_path):
    r = run_episode(ToyAutofocusTask(), HillClimbPolicy(), 0, tmp_path, 4)
    assert not r.log_path.with_name(r.log_path.stem + '_frames').exists()
    assert not any(p.name.endswith('_frames') for p in tmp_path.iterdir())


def test_step_frames_are_small_valid_pngs_for_every_imaging_step(tmp_path):
    from matplotlib import image as mpimg
    r = run_episode(ToyAutofocusTask(), HillClimbPolicy(), 0, tmp_path, 5, save_step_frames=True)
    frames = r.log_path.with_name(r.log_path.stem + '_frames')
    rows = [x for x in read_log(r.log_path) if x['kind'] == 'step']
    imaging = [x['step'] for x in rows if x['action'] != 'finish' and not x['error']]
    assert imaging[:2] == [0, 1]
    assert sorted(p.name for p in frames.iterdir()) == [f'step_{s:04d}.png' for s in imaging]
    for p in frames.iterdir():
        assert p.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
        img = mpimg.imread(p)
        assert max(img.shape[:2]) <= 256 and img.shape[0] > 8           # toy frames are 128 px: stride 1


def test_step_frames_downsample_large_and_rgb_frames(tmp_path):
    import numpy as np
    from matplotlib import image as mpimg
    from mic_agent import episode as ep
    from mic_agent.instrument import Observation
    big = Observation({}, {'image': np.random.default_rng(0).random((600, 300))}, 'image')
    rgb = Observation({}, {'image': np.random.default_rng(1).random((100, 520, 3))}, 'image')
    ep._save_step_frame(tmp_path / 'f', 0, big)
    ep._save_step_frame(tmp_path / 'f', 3, rgb)
    a, b = mpimg.imread(tmp_path / 'f' / 'step_0000.png'), mpimg.imread(tmp_path / 'f' / 'step_0003.png')
    assert a.shape[:2] == (200, 100)                                      # stride ceil(600 / 256) = 3
    assert b.shape[:2] == (34, 174) and b.shape[2] in (3, 4)              # stride ceil(520 / 256) = 3


def test_step_frames_never_import_pyplot_or_tkinter(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[1] / 'src')
    code = ('import sys\n'
            + BLOCK_DTM +
            'from mic_agent.tasks import ToyAutofocusTask\n'
            'from mic_agent.policies import HillClimbPolicy\n'
            'from mic_agent.episode import run_episode\n'
            f'r = run_episode(ToyAutofocusTask(), HillClimbPolicy(), 0, {str(tmp_path)!r}, 3, save_step_frames=True)\n'
            'assert any(r.log_path.with_name(r.log_path.stem + "_frames").iterdir())\n'
            'bad = sorted(m for m in sys.modules if m.startswith(("matplotlib.pyplot", "tkinter", "_tkinter")))\n'
            'print("BAD", bad)\n')
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300,
                         env={**__import__('os').environ, 'PYTHONPATH': src})
    assert out.returncode == 0, out.stderr[-2000:]
    assert 'BAD []' in out.stdout, out.stdout
