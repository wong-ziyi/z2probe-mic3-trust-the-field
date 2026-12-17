# Porting notes

`z2probe-mic3-trust-the-field` was exported file by file from an explicit list and audited before it was written.

- Commit 1 holds only the MIT `LICENSE` with the line `Copyright (c) 2026 Okayama University`. Commit 2 holds this tree.
- Start a new history here. Never push or merge commits, branches or tags of another repository.
- Keep weights, datasets and run outputs out of Git. Pin them in `artifacts/manifest.json`.
- Check the licence of every figure and dashboard image before it is committed.
- Fill every field still in double braces in `README.md`, and delete what does not apply.
- Versions follow Semantic Versioning 2.0.0. `pyproject.toml` starts at `1.0.3`. Each release is an annotated tag, `git tag -a vX.Y.Z -m "..."`, on a commit whose `pyproject.toml` declares `X.Y.Z` (`1.0.0rc1` for `v1.0.0-rc.1`). A published tag is never moved or deleted.
- `src/mic_agent/tasks.py` lists tasks for twin adapters that are not included here (dtm_afm, dtm_stem, sparse). Using one raises an ImportError that says so.

Repository topics: `microscopy`, `electron-holography`, `tem`, `uncertainty-quantification`, `sequential-stopping`, `metrology`, `direct-electron-detector`, `scientific-computing`.
