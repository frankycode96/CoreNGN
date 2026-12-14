"""Read-only fingerprint regression tests using temporary Git repositories."""

import os
import subprocess

import pytest
from adapters.refresh import fingerprint as refresh


def git(repo, *args):
    return subprocess.check_output(  # noqa: S603 - fixed Git CLI in temporary repositories
        ["git", "-C", str(repo), *args],  # noqa: S607 - Git is a test prerequisite
        stderr=subprocess.STDOUT,
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Refresh Test")
    git(root, "config", "user.email", "test@example.test")
    (root / "module.py").write_bytes(b"x=1\n")
    git(root, "add", "module.py")
    git(root, "commit", "-qm", "Initial test commit")
    return root


def test_selects_branch_head_and_staged_objects(repo):
    base = refresh.fingerprint(repo)
    assert refresh.fingerprint(repo) == base
    git(repo, "checkout", "-qb", "same-commit")
    assert refresh.fingerprint(repo) != base
    git(repo, "checkout", "-q", "main")
    assert refresh.fingerprint(repo) == base
    tracked = repo / "module.py"
    tracked.write_bytes(b"x=2\n")
    git(repo, "add", "module.py")
    tracked.write_bytes(b"x=1\n")
    staged = refresh.fingerprint(repo)
    assert staged != base
    git(repo, "commit", "-qm", "Different staged blob")
    assert refresh.fingerprint(repo) not in {staged, base}


def test_detects_same_status_same_size_edits_and_untracked_changes(repo):
    tracked = repo / "module.py"
    tracked.write_bytes(b"x=2\n")
    first = refresh.fingerprint(repo)
    status = git(repo, "status", "--porcelain")
    tracked.write_bytes(b"x=3\n")
    assert git(repo, "status", "--porcelain") == status
    assert refresh.fingerprint(repo) != first
    before_remove = refresh.fingerprint(repo)
    tracked.unlink()
    assert refresh.fingerprint(repo) != before_remove
    extra = repo / "città.py"
    extra.write_bytes(b"a=1\n")
    before = refresh.fingerprint(repo)
    extra.write_bytes(b"a=2\n")
    assert refresh.fingerprint(repo) != before


def test_ignored_inputs_and_git_exclude_contents_are_conservatively_hashed(repo, tmp_path):
    ignored = repo / "ignored.py"
    exclude = tmp_path / "exclude"
    exclude.write_bytes(b"ignored.py\n")
    git(repo, "config", "core.excludesFile", str(exclude))
    ignored.write_bytes(b"a=1\n")
    assert git(repo, "status", "--porcelain") == b""
    before = refresh.fingerprint(repo)
    ignored.write_bytes(b"a=2\n")
    assert refresh.fingerprint(repo) != before
    changed = refresh.fingerprint(repo)
    exclude.write_bytes(b"ignored.py\nother.py\n")
    assert refresh.fingerprint(repo) != changed


def test_linked_worktree_inherits_shared_git_excludes(repo, tmp_path):
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "--detach", "-q", str(linked))
    before = refresh.fingerprint(linked)
    assert before != refresh.fingerprint(repo)
    (repo / ".git" / "info" / "exclude").write_bytes(b"new_rule.py\n")
    assert refresh.fingerprint(linked) != before


def test_fingerprint_includes_inherited_graphifyignore(repo):
    sub = repo / "subdir"
    sub.mkdir()
    (sub / "candidate.py").write_bytes(b"x=1\n")
    before = refresh.fingerprint(sub)
    (repo / ".graphifyignore").write_bytes(b"subdir/candidate.py\n")
    assert refresh.fingerprint(sub) != before


def test_link_changes_but_never_reads_an_external_target(repo, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"a=1\n")
    link = repo / "link.py"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available to the test account")
    original = refresh.fingerprint(repo)
    outside.write_bytes(b"a=2\n")
    assert refresh.fingerprint(repo) == original
    link.unlink()
    link.symlink_to(tmp_path / "dangling.py")
    assert refresh.fingerprint(repo) != original
    (repo / ".graphifyignore").symlink_to(outside)
    with pytest.raises(refresh.FingerprintUnavailable, match="ignore file is a symlink"):
        refresh.fingerprint(repo)


@pytest.mark.parametrize("limits", [refresh.Limits(entries=0), refresh.Limits(bytes=2), refresh.Limits(git_bytes=2)])
def test_partial_scans_do_not_produce_a_fingerprint(repo, limits):
    with pytest.raises(refresh.FingerprintUnavailable, match="limit"):
        refresh.fingerprint(repo, limits=limits)


def test_mid_scan_rewrite_prevents_certification(repo, monkeypatch):
    original = refresh._Scan._content

    def mutate(self, path, st):
        value = original(self, path, st)
        if path.name == "module.py":
            path.write_bytes(b"worktree changed\n")
        return value

    monkeypatch.setattr(refresh._Scan, "_content", mutate)
    with pytest.raises(refresh.FingerprintUnavailable, match="changed"):
        refresh.fingerprint(repo)
