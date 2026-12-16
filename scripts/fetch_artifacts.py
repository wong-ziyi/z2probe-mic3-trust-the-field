#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download the pinned model weights and datasets of this repository and check their SHA-256.

    python scripts/fetch_artifacts.py [--tier eval|train|all]    # download what is missing, check everything
    python scripts/fetch_artifacts.py --verify                   # check the files on disk only (no network)
    python scripts/fetch_artifacts.py --dry-run                  # check the manifest and print the plan

The manifest (``artifacts/manifest.json``) is ``{"schema_version": 1, "artifacts": [...]}``. Every entry has ``name``,
``tier`` (``eval`` or ``train``), ``local_path`` (below ``--out-dir``), ``sha256``, ``license`` and ``source_type``:

* ``huggingface``: ``repo_id``, ``filename``, ``revision`` and optionally ``repo_type`` (``model`` or ``dataset``);
* ``url``: ``url`` (https only).

``size_bytes`` is optional; without it a download stops at 10 GiB. ``description`` is optional. Any other field is
refused.

A Hugging Face revision, also one inside a Hub ``url``, must be the full 40-character commit SHA. Branches and tags can
move, so they are refused, also when a server redirects to one. ``--allow-floating-revision`` accepts them for
development only, never for a release.

A file reaches its final path only after its size and SHA-256 matched. A file already there with other content is moved
aside to a new ``<name>.<random>.corrupt``. No path may pass through a symbolic link. Files are readable by you only.

Downloads are anonymous. If the environment variable ``HF_TOKEN`` is set (for a private repository), it is sent to
https://huggingface.co and to no other host.

Messages call an artifact by its position in the manifest, ``artifact[0]`` first. They never show its name, its paths,
its URL or a refused value, because each of these can hold a secret.

Standard library only. Needs Linux or macOS. Exit 0: all selected files are present and correct. 1: a download or a check
failed. 2: bad manifest or option.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

TIERS = ('eval', 'train')
COMMIT = re.compile(r'[0-9a-fA-F]{40}')
REPO_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}')
NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}')
FIELDS = {'name', 'description', 'tier', 'source_type', 'local_path', 'sha256', 'size_bytes', 'license'}
SOURCE_FIELDS = {'huggingface': {'repo_id', 'repo_type', 'filename', 'revision'}, 'url': {'url'}}
HUB_HOST = 'huggingface.co'
CHUNK = 1 << 20
MAX_BYTES = 10 << 30           # used when an entry has no size_bytes
SOCKET_SECONDS = 60
MAX_SECONDS = 6 * 3600         # for one download


class ManifestError(ValueError):
    """The manifest asks for something unsafe or is incomplete."""


class FetchError(RuntimeError):
    """A download failed or a file does not match its SHA-256."""


# ---------------------------------------------------------------- manifest
def _text(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ManifestError(f'{what} must be one non-empty line of text')
    return value


def _relative(value, what: str) -> tuple[str, ...]:
    """The components of a plain relative path."""
    value = _text(value, what)
    parts = tuple(value.split('/'))
    if '\\' in value or ':' in value or any(p in ('', '.', '..') or p != p.strip() for p in parts):
        raise ManifestError(f'{what} must be a plain relative path')
    return parts


def check_url(url):
    """Split an https URL. Refuses other schemes, credentials, bad ports and unusual characters."""
    if not isinstance(url, str) or not url.isascii() or re.search(r'[\x00-\x20\x7f\\]', url):
        raise ManifestError('url must be a plain https URL')
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        raise ManifestError('url is malformed') from None
    if parts.scheme != 'https' or not parts.hostname:
        raise ManifestError('only https URLs are allowed')
    if '@' in parts.netloc:
        raise ManifestError('url must not hold credentials')
    if port == 0:
        raise ManifestError('url has an invalid port')
    return parts


def _is_hub(host: str) -> bool:
    host = host.lower().rstrip('.')
    return any(host == h or host.endswith('.' + h) for h in ('huggingface.co', 'hf.co'))


def check_hub_url(parts, redirected: bool = False) -> None:
    """A Hub URL must read .../resolve/<commit SHA>/<file>, so that it cannot follow a branch. After a redirect the Hub
    also serves .../resolve-cache/<type>/<account>/<name>/<commit SHA>/<file>, and storage hosts below hf.co serve
    content by its hash through signed URLs that name no branch."""
    names = [urllib.parse.unquote(p) for p in parts.path.split('/') if p]
    at = next((i for i, n in enumerate(names) if n in ('resolve', 'raw', 'blob')), None)
    if at is not None:
        pinned = len(names) > at + 2 and COMMIT.fullmatch(names[at + 1])
    elif redirected and names[:2] == ['api', 'resolve-cache']:
        pinned = len(names) > 6 and COMMIT.fullmatch(names[5])
    else:
        host = parts.hostname.lower().rstrip('.')
        pinned = redirected and host not in ('huggingface.co', 'www.huggingface.co', 'hf.co')
    if not pinned:
        raise ManifestError('a Hugging Face url must hold /resolve/<40-character commit SHA>/')


def check_entry(entry, index: int = 0, allow_floating: bool = False) -> dict:
    """Validate one manifest entry. Raises ManifestError."""
    label = f'artifact[{index}]'
    if not isinstance(entry, dict):
        raise ManifestError(f'{label}: must be a JSON object')
    try:
        if not isinstance(entry.get('name'), str) or not NAME.fullmatch(entry['name']):
            raise ManifestError('name must be a short identifier')
        if not isinstance(entry.get('tier'), str) or entry['tier'] not in TIERS:
            raise ManifestError(f'tier must be one of {TIERS}')
        _text(entry.get('license'), 'license')
        if not isinstance(entry.get('description', ''), str):
            raise ManifestError('description must be text')
        if not isinstance(entry.get('sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
            raise ManifestError('sha256 must be a string of 64 lower-case hexadecimal characters')
        if 'size_bytes' in entry and (type(entry['size_bytes']) is not int or entry['size_bytes'] < 0):
            raise ManifestError('size_bytes must be a whole number')
        _relative(entry.get('local_path'), 'local_path')
        source = entry.get('source_type')
        if not isinstance(source, str) or source not in SOURCE_FIELDS:
            raise ManifestError('source_type must be "huggingface" or "url"')
        if set(entry) - FIELDS - SOURCE_FIELDS[source]:
            raise ManifestError(f'has an unknown field; a {source} entry may have '
                                f'{", ".join(sorted(FIELDS | SOURCE_FIELDS[source]))}')
        if source == 'url':
            parts = check_url(entry.get('url'))
            if _is_hub(parts.hostname) and not allow_floating:
                check_hub_url(parts)
        else:
            if not isinstance(entry.get('repo_id'), str) or not REPO_ID.fullmatch(entry['repo_id']):
                raise ManifestError('repo_id must look like "account/name"')
            if entry.get('repo_type', 'model') not in ('model', 'dataset'):
                raise ManifestError('repo_type must be "model" or "dataset"')
            _relative(entry.get('filename'), 'filename')
            revision = entry.get('revision')
            if not allow_floating and not (isinstance(revision, str) and COMMIT.fullmatch(revision)):
                raise ManifestError('revision must be the full 40-character commit SHA')
            if allow_floating and revision not in (None, '') and \
                    not (isinstance(revision, str) and re.fullmatch(r'[A-Za-z0-9._/-]{1,100}', revision)):
                raise ManifestError('revision is not a valid ref')
    except ManifestError as exc:
        raise ManifestError(f'{label}: {exc}') from None
    return entry


def _unique_keys(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ManifestError('an object has a duplicate key')
    return dict(pairs)


def load_manifest(path, allow_floating: bool = False) -> list[dict]:
    """Read the manifest and validate every entry, whatever tier is selected."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=_unique_keys)
    except ManifestError:
        raise
    except json.JSONDecodeError as exc:
        raise ManifestError(f'not valid JSON (line {exc.lineno}, column {exc.colno})') from None
    except (OSError, ValueError, RecursionError) as exc:
        raise ManifestError(f'cannot read the manifest ({type(exc).__name__})') from None
    if not isinstance(data, dict) or type(data.get('schema_version')) is not int or data['schema_version'] != 1 or \
            not isinstance(data.get('artifacts'), list) or len(data) != 2:
        raise ManifestError('the manifest needs "schema_version": 1 and an "artifacts" list, and nothing else')
    entries = [check_entry(e, n, allow_floating) for n, e in enumerate(data['artifacts'])]
    if len({e['name'].casefold() for e in entries}) != len(entries):
        raise ManifestError('two artifacts share one name')
    return entries


# ---------------------------------------------------------------- paths
def open_folder(path: str, create: bool = False) -> int | None:
    """Open a folder one component at a time from the root, refusing every symbolic link on the way. Returns a
    descriptor, or None when the folder does not exist and ``create`` is off. Everything written later is relative to
    this descriptor, so swapping a folder for a link in the meantime has no effect."""
    if os.open not in os.supports_dir_fd:
        raise ManifestError('this system cannot open files safely: use Linux or macOS')
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, 'O_PATH', os.O_RDONLY) | getattr(os, 'O_CLOEXEC', 0)
    fd = os.open('/', flags)
    try:
        for part in PurePosixPath(os.path.abspath(path)).parts[1:]:
            try:
                new = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    os.close(fd)
                    return None
                try:
                    os.mkdir(part, 0o700, dir_fd=fd)
                except FileExistsError:
                    pass
                new = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = new
    except OSError as exc:
        os.close(fd)
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
            raise ManifestError('a folder on the way is a symbolic link or a file') from None
        raise ManifestError(f'a folder cannot be opened ({errno.errorcode.get(exc.errno, "error")})') from None
    return fd


def open_file(folder: int, name: str) -> int | None:
    """Open an existing regular file for reading without following a link, or return None when there is none."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise ManifestError('the local path is a symbolic link') from None
        raise FetchError('the local file cannot be read') from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ManifestError('the local path is not a regular file')
    return fd


def _path_key(path) -> tuple[str, ...]:
    """A path as a file system that ignores case and Unicode spelling compares it (macOS, Windows shares)."""
    return tuple(unicodedata.normalize('NFC', unicodedata.normalize('NFC', p).casefold()) for p in Path(path).parts)


def plan_paths(entries: list[dict], out_dir, manifest) -> list[Path]:
    """The destination of every artifact of every tier. Refuses links, the manifest itself, two artifacts whose paths
    are equal or lie inside each other, and two names of one existing file."""
    root = os.path.abspath(out_dir)
    real_manifest = os.path.realpath(manifest)
    about = os.stat(real_manifest)
    taken, files, found = {_path_key(real_manifest): 'the manifest'}, {(about.st_dev, about.st_ino): 'the manifest'}, []
    for n, entry in enumerate(entries):
        target = Path(root, *_relative(entry['local_path'], 'local_path'))
        key = _path_key(target)
        try:
            for other, what in taken.items():
                if key[:len(other)] == other or other[:len(key)] == key:
                    raise ManifestError(f'local_path collides with {what}')
            folder = open_folder(str(target.parent))
            if folder is not None:
                try:
                    fd = open_file(folder, target.name)
                    if fd is not None:
                        about = os.fstat(fd)
                        os.close(fd)
                        what = files.setdefault((about.st_dev, about.st_ino), f'artifact[{n}]')
                        if what != f'artifact[{n}]':
                            raise ManifestError(f'local_path is another name of {what}')
                finally:
                    os.close(folder)
        except (ManifestError, FetchError) as exc:
            raise ManifestError(f'artifact[{n}]: {exc}') from None
        taken[key] = f'artifact[{n}]'
        found.append(target)
    return found


# ---------------------------------------------------------------- download
def _authorize(request) -> None:
    """Add HF_TOKEN to a request for https://huggingface.co itself. urllib does not copy this header to a redirect."""
    token = os.environ.get('HF_TOKEN')
    parts = check_url(request.full_url)
    if token and parts.hostname == HUB_HOST and parts.port in (None, 443):
        if not re.fullmatch(r'[\x21-\x7e]+', token):
            raise FetchError('HF_TOKEN is not a plain token')
        request.add_unredirected_header('Authorization', f'Bearer {token}')


class _Redirects(urllib.request.HTTPRedirectHandler):
    """Checks every hop as strictly as the first URL."""

    def __init__(self, allow_floating: bool, deadline: float):
        self.allow_floating, self.deadline = allow_floating, deadline

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _in_time(self.deadline)
        try:
            parts = check_url(newurl)
        except ManifestError:
            raise FetchError('the server redirects to an address that is not a plain https URL') from None
        if _is_hub(parts.hostname) and not self.allow_floating:
            try:
                check_hub_url(parts, redirected=True)
            except ManifestError:
                raise FetchError('the server redirects to a Hugging Face address without a commit SHA') from None
        if fp is not None:
            fp.close()                         # urllib would read the whole body of the redirect answer
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            _authorize(new)
        return new


def _in_time(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise FetchError('took too long; download removed')


def open_https(url: str, allow_floating: bool, deadline: float):
    """Open an https URL as a binary stream."""
    check_url(url)
    request = urllib.request.Request(url, headers={'User-Agent': 'fetch-artifacts'})
    _authorize(request)
    return urllib.request.build_opener(_Redirects(allow_floating, deadline)).open(request, timeout=SOCKET_SECONDS)


def source_url(entry: dict) -> str:
    if entry['source_type'] == 'url':
        return entry['url']
    quote = urllib.parse.quote
    prefix = 'datasets/' if entry.get('repo_type', 'model') == 'dataset' else ''
    return f'https://{HUB_HOST}/{prefix}{entry["repo_id"]}/resolve/{quote(entry.get("revision") or "main", safe="")}/' \
           f'{quote(entry["filename"])}'


def origin(url: str) -> str:
    """The only part of a URL that may be printed."""
    return f'https://{check_url(url).hostname}'


def digest_of(fd: int) -> str:
    """SHA-256 of an open file. Closes it."""
    digest = hashlib.sha256()
    with os.fdopen(fd, 'rb') as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def _new_file(folder: int, pattern: str) -> tuple[int, str]:
    """Create a file under a name nobody uses yet, readable by the owner only. ``*`` in ``pattern`` is random."""
    while True:
        name = pattern.replace('*', secrets.token_hex(8))
        try:
            return os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder), name
        except FileExistsError:
            continue


def _publish(folder: int, part: str, name: str) -> None:
    """Give a finished download its final name. A hard link does this in one step that never replaces a file."""
    taken = 'another process created the local file; download removed'
    try:
        os.link(part, name, src_dir_fd=folder, dst_dir_fd=folder, follow_symlinks=False)     # fails if it exists
    except FileExistsError:
        raise FetchError(taken) from None
    except (OSError, NotImplementedError):     # no hard links here: check, then rename (two steps)
        fd = open_file(folder, name)
        if fd is not None:
            os.close(fd)
            raise FetchError(taken) from None
        os.rename(part, name, src_dir_fd=folder, dst_dir_fd=folder)
    else:
        os.unlink(part, dir_fd=folder)


def _same_folder(folder: int, path: str) -> bool:
    """Whether ``path`` still leads to the folder that was opened before the download."""
    try:
        now = open_folder(path)
    except ManifestError:
        return False
    if now is None:
        return False
    try:
        return os.path.samestat(os.fstat(now), os.fstat(folder))
    finally:
        os.close(now)


def download(entry: dict, folder: int, target: Path, allow_floating: bool = False) -> None:
    """Stream into a new file in the open ``folder`` and publish it only if its size and SHA-256 match. Size and time
    are checked while the data arrive."""
    limit = entry.get('size_bytes')
    cap, deadline = MAX_BYTES if limit is None else limit, time.monotonic() + MAX_SECONDS
    fd, part = _new_file(folder, '.partial-*')
    try:
        digest, total = hashlib.sha256(), 0
        with os.fdopen(fd, 'wb') as out:
            _in_time(deadline)
            with open_https(source_url(entry), allow_floating, deadline) as source:
                while True:
                    _in_time(deadline)
                    block = source.read1(min(CHUNK, cap + 1 - total))      # one network read, so time is checked often
                    _in_time(deadline)
                    if not block:
                        break
                    total += len(block)
                    if total > cap:
                        raise FetchError(f'larger than {cap} bytes; download removed')
                    digest.update(block)
                    out.write(block)
        if limit is not None and total != limit:
            raise FetchError(f'{total} bytes instead of {limit}; download removed')
        if digest.hexdigest() != entry['sha256']:
            raise FetchError('SHA-256 mismatch; download removed')
        if not _same_folder(folder, str(target.parent)):
            raise FetchError('the output folder was replaced during the download; download removed')
        _publish(folder, part, target.name)
        part = None
    finally:
        if part is not None:
            os.unlink(part, dir_fd=folder)


def ensure(entry: dict, target: Path, verify_only: bool, allow_floating: bool = False) -> str:
    """Make sure the artifact is present and correct. Returns what was done and raises FetchError otherwise."""
    folder = open_folder(str(target.parent), create=not verify_only)
    if folder is None:
        raise FetchError('missing')
    try:
        fd = open_file(folder, target.name)
        if fd is not None:
            size, limit = os.fstat(fd).st_size, entry.get('size_bytes')
            if digest_of(fd) == entry['sha256']:
                if limit not in (None, size):
                    raise FetchError(f'the SHA-256 matches but size_bytes is wrong: the file has {size} bytes')
                return 'verified'
            if verify_only:
                raise FetchError('SHA-256 mismatch')
            spare, aside = _new_file(folder, f'{target.name}.*.corrupt')
            os.close(spare)
            os.replace(target.name, aside, src_dir_fd=folder, dst_dir_fd=folder)     # onto our own new, empty file
            raise FetchError('SHA-256 mismatch; the file was moved aside (*.corrupt), run again to download it')
        if verify_only:
            raise FetchError('missing')
        download(entry, folder, target, allow_floating)
        return 'downloaded and verified'
    finally:
        os.close(folder)


def describe(exc: Exception) -> str:
    """A failure in words of this script only. Library messages can repeat a URL or a path, so they are not shown."""
    if isinstance(exc, (FetchError, ManifestError)):
        return str(exc)
    code = getattr(exc, 'code', None)
    if code == 429:
        return 'the server answered 429 (too many requests): wait five minutes'
    return f'the server answered {code}' if isinstance(code, int) else f'download failed ({type(exc).__name__})'


# ---------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--manifest', type=Path, default=Path('artifacts/manifest.json'))
    ap.add_argument('--out-dir', type=Path, default=Path('artifacts'))
    ap.add_argument('--tier', choices=('all', *TIERS), default='all')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='only check files already on disk')
    mode.add_argument('--dry-run', action='store_true', help='print the plan; no network, nothing written')
    ap.add_argument('--allow-floating-revision', action='store_true',
                    help='development only: accept a Hugging Face branch or tag; never use it for a release')
    args = ap.parse_args(argv)
    try:
        entries = load_manifest(args.manifest, args.allow_floating_revision)
        targets = plan_paths(entries, args.out_dir, args.manifest)
    except ManifestError as exc:
        print(f'manifest error: {exc}', file=sys.stderr)
        return 2
    if args.allow_floating_revision:
        print('warning: floating revisions are allowed; this run is not reproducible', file=sys.stderr)
    if os.environ.get('HF_TOKEN') and not args.verify and not args.dry_run:
        print('note: HF_TOKEN is set and goes to huggingface.co; a reader without it may not see the same',
              file=sys.stderr)
    plan = [(n, e, t) for n, (e, t) in enumerate(zip(entries, targets)) if args.tier in ('all', e['tier'])]
    if not plan:
        print(f'no artifacts listed for tier {args.tier}')
    failed = 0
    for n, entry, target in plan:
        label = f'artifact[{n}] ({entry["tier"]})'
        if args.dry_run:
            print(f'{label}: from {origin(source_url(entry))}')
            continue
        try:
            print(f'{label}: {ensure(entry, target, args.verify, args.allow_floating_revision)}')
        except Exception as exc:  # noqa: BLE001  any failure is reported, the rest still runs, and the exit is 1
            failed += 1
            print(f'{label}: FAILED: {describe(exc)}', file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
