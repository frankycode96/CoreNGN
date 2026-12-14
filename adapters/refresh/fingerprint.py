"""Conservative, read-only refresh fingerprint for a Git worktree."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Timer

FINGERPRINT_VERSION = "git-worktree-v1"


class FingerprintUnavailable(RuntimeError):
    """The caller must not treat a failed or incomplete scan as unchanged."""


@dataclass(frozen=True)
class Limits:
    entries: int = 50_000
    bytes: int = 512 * 1024 * 1024
    git_bytes: int = 8 * 1024 * 1024
    git_timeout: float = 10.0


DEFAULT_LIMITS = Limits()


def _kill(process: subprocess.Popen) -> None:
    with suppress(OSError):
        process.kill()


def _git(root: Path, git: str, limits: Limits, *args: str, missing: bool = False) -> bytes:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_PREFIX"):
        env.pop(key, None)
    env["GIT_OPTIONAL_LOCKS"] = "0"
    with subprocess.Popen(  # noqa: S603 - resolved Git executable; only fixed read-only commands
        [git, "-C", str(root), *args], env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as process:
        if process.stdout is None:
            raise FingerprintUnavailable("Git output is unavailable")
        timer = Timer(limits.git_timeout, _kill, (process,))
        timer.daemon = True
        timer.start()
        try:
            data = process.stdout.read(limits.git_bytes + 1)
            if len(data) > limits.git_bytes:
                _kill(process)
                raise FingerprintUnavailable("Git output exceeds the fingerprint limit")
            status = process.wait()
        finally:
            timer.cancel()
        if status != 0 and not (missing and status == 1 and not data):
            raise FingerprintUnavailable("Git could not provide a complete snapshot")
        return data


def _snapshot(root: Path, git: str, limits: Limits) -> tuple[bytes, ...]:
    return (
        _git(root, git, limits, "rev-parse", "--verify", "--quiet", "HEAD", missing=True),
        _git(root, git, limits, "symbolic-ref", "--quiet", "HEAD", missing=True),
        _git(root, git, limits, "ls-files", "--stage", "--full-name", "-z"),
        _git(root, git, limits, "rev-parse", "--path-format=absolute", "--git-path", "info/exclude"),
        _git(root, git, limits, "config", "--path", "--get", "core.excludesFile", missing=True),
    )


def _signature(st: os.stat_result) -> tuple[int, ...]:
    return st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _is_link(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


class _Scan:
    def __init__(self, limits: Limits):
        self.limits = limits
        self.remaining = limits.bytes
        self.entries = 0
        self.digest = hashlib.sha256()
        self.snapshots: dict[Path, tuple[int, ...] | None] = {}

    def add(self, *parts: bytes) -> None:
        for part in parts:
            self.digest.update(len(part).to_bytes(8, "big"))
            self.digest.update(part)

    def _content(self, path: Path, st: os.stat_result) -> bytes:
        if st.st_size > self.remaining:
            raise FingerprintUnavailable("Worktree byte limit exceeded")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        digest = hashlib.sha256()
        with os.fdopen(os.open(path, flags), "rb") as stream:
            if _signature(os.fstat(stream.fileno())) != _signature(st):
                raise FingerprintUnavailable("Worktree changed during fingerprinting")
            size = 0
            while chunk := stream.read(min(65536, self.remaining + 1)):
                size += len(chunk)
                self.remaining -= len(chunk)
                if self.remaining < 0:
                    raise FingerprintUnavailable("Worktree byte limit exceeded")
                digest.update(chunk)
            if size != st.st_size or _signature(os.fstat(stream.fileno())) != _signature(st):
                raise FingerprintUnavailable("Worktree changed during fingerprinting")
        return digest.digest()

    def entry(self, path: Path, label: bytes, *, source: str = "tree") -> None:
        try:
            st = path.lstat()
        except FileNotFoundError:
            if source == "tree":
                raise
            self.snapshots[path] = None
            self.add(source.encode(), label, b"missing")
            return
        self.snapshots[path] = _signature(st)
        # Never follow worktree symlinks or Windows reparse points.
        if _is_link(st):
            if source != "tree" or path.name in {".gitignore", ".graphifyignore"}:
                raise FingerprintUnavailable("An ignore file is a symlink or reparse point")
            self.add(source.encode(), label, b"link", os.fsencode(os.readlink(path)))
        elif stat.S_ISDIR(st.st_mode) and source == "tree":
            if path.resolve(strict=True) != path:
                raise FingerprintUnavailable("A worktree directory changed during fingerprinting")
            self.add(b"tree", label, b"dir")
            children = []
            with os.scandir(path) as iterator:
                for child in iterator:
                    if child.name == ".git":
                        continue
                    self.entries += 1
                    if self.entries > self.limits.entries:
                        raise FingerprintUnavailable("Worktree entry limit exceeded")
                    children.append(child.name)
            for name in sorted(children, key=os.fsencode):
                self.entry(path / name, label + b"/" + os.fsencode(name))
        elif stat.S_ISREG(st.st_mode):
            self.add(source.encode(), label, b"file", str(stat.S_IMODE(st.st_mode)).encode(), self._content(path, st))
        else:
            raise FingerprintUnavailable("Unsupported file type in fingerprint inputs")

    def verify(self) -> None:
        for path, before in self.snapshots.items():
            try:
                after = _signature(path.lstat())
            except FileNotFoundError:
                after = None
            if after != before:
                raise FingerprintUnavailable("Worktree changed during fingerprinting")


def _authorized_git_root(path: Path, roots: tuple[Path, ...]) -> Path:
    def authorized(target: Path) -> bool:
        return any(target.is_relative_to(root) for root in roots)

    def metadata_dir(target: Path) -> Path:
        normalized = Path(os.path.abspath(target))
        if not authorized(normalized):
            raise FingerprintUnavailable("Git metadata is outside the daemon allowlist")
        resolved = normalized.resolve(strict=True)
        if not authorized(resolved):
            raise FingerprintUnavailable("Git metadata is outside the daemon allowlist")
        return resolved

    def pointer(file: Path, prefix: bytes) -> Path:
        st = file.lstat()
        if _is_link(st) or not stat.S_ISREG(st.st_mode) or st.st_size > 8192:
            raise FingerprintUnavailable("Unsupported Git metadata pointer")
        with file.open("rb") as stream:
            raw = stream.read(8193).strip()
        if not raw.startswith(prefix) or len(raw) > 8192 or not raw[len(prefix):].strip():
            raise FingerprintUnavailable("Invalid Git metadata pointer")
        return metadata_dir(file.parent / os.fsdecode(raw[len(prefix):].strip()))

    for current in (path, *path.parents):
        if not authorized(current):
            break
        marker = current / ".git"
        try:
            st = marker.lstat()
        except FileNotFoundError:
            continue
        if _is_link(st):
            raise FingerprintUnavailable("Git metadata marker cannot be a symlink")
        git_dir = metadata_dir(marker) if stat.S_ISDIR(st.st_mode) else pointer(marker, b"gitdir:")
        with suppress(FileNotFoundError):
            pointer(git_dir / "commondir", b"")
        return current
    raise FingerprintUnavailable("No Git worktree root inside the daemon allowlist")


def fingerprint(
    root: Path | str, *, limits: Limits = DEFAULT_LIMITS, allowed_roots: tuple[Path, ...] | None = None
) -> str:
    """Hash a stable Git/worktree snapshot, or raise without returning any partial digest."""
    git = shutil.which("git")
    if git is None:
        raise FingerprintUnavailable("Git is unavailable")
    try:
        path = Path(root).resolve(strict=True)
        expected = _authorized_git_root(path, allowed_roots) if allowed_roots is not None else None
        git_root_output = _git(path, git, limits, "rev-parse", "--show-toplevel").rstrip(b"\r\n")
        raw_git_root = Path(os.fsdecode(git_root_output))
        if expected is not None and raw_git_root != expected:
            raise FingerprintUnavailable("Git returned an unexpected worktree root")
        git_root = raw_git_root.resolve(strict=True)
        git_before = _snapshot(git_root, git, limits)
        scan = _Scan(limits)
        scan.add(FINGERPRINT_VERSION.encode(), *git_before)
        scan.entry(path, b"")
        # Graphify also considers ignore rules inherited from the VCS root and
        # Git's repo-local and global ignore sources, even when outside `path`.
        current = path
        while current != git_root:
            if not current.is_relative_to(git_root):
                raise FingerprintUnavailable("Graph root is not inside the Git worktree")
            current = current.parent
            for name in (".gitignore", ".graphifyignore"):
                ignore = current / name
                scan.entry(ignore, os.fsencode(ignore), source="ignore")
        info_raw, global_raw = git_before[-2:]
        info = Path(os.fsdecode(info_raw.rstrip(b"\r\n")))
        xdg = Path(os.environ.get("XDG_CONFIG_HOME", ""))
        global_ignore = Path(os.fsdecode(global_raw.rstrip(b"\r\n"))).expanduser() if global_raw else (
            (xdg if xdg.is_absolute() else Path.home() / ".config") / "git" / "ignore"
        )
        for ignore in (git_root / info, git_root / global_ignore):
            scan.entry(ignore, os.fsencode(ignore), source="ignore")
        if _snapshot(git_root, git, limits) != git_before:
            raise FingerprintUnavailable("Git state changed during fingerprinting")
        scan.verify()
        return scan.digest.hexdigest()
    except (OSError, ValueError, RecursionError) as exc:
        raise FingerprintUnavailable("Could not read a complete Git/worktree snapshot") from exc
