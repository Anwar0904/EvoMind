"""Collect code and dependency-file provenance for local experiments."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _git_output(project_root: Path, *arguments: str) -> str:
    """Run a fixed Git command without invoking a shell."""
    result = subprocess.run(
        ["git", "-C", str(project_root), *arguments],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout.strip()


def collect_code_provenance(
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, object]:
    """Record the current commit, working-tree state, and requirements hash.

    A dirty working tree means the commit alone cannot identify all code
    used in the experiment. Ignored files are not included in this check.

    The requirements hash identifies the file's exact contents; it does
    not verify that the installed environment matches that file.
    """
    root = Path(project_root).resolve()

    if not root.is_dir():
        raise ValueError("The project root must be an existing directory.")

    requirements_path = root / "requirements-ai.txt"
    requirements_hash = hashlib.sha256(
        requirements_path.read_bytes()
    ).hexdigest()

    code_commit: str | None = None
    working_tree_dirty: bool | None = None
    git_status = "unavailable"

    try:
        # Prevent accidentally recording a containing repository.
        repository_root = Path(
            _git_output(root, "rev-parse", "--show-toplevel")
        ).resolve()

        if repository_root == root:
            commit = _git_output(root, "rev-parse", "--verify", "HEAD")
            changes = _git_output(
                root,
                "status",
                "--porcelain",
                "--untracked-files=all",
            )
            code_commit = commit
            working_tree_dirty = bool(changes)
            git_status = "available"
        else:
            git_status = "root_mismatch"

    except (OSError, subprocess.SubprocessError):
        # Missing Git or repository metadata must not produce fake values.
        pass

    return {
        "code_commit": code_commit,
        "working_tree_dirty": working_tree_dirty,
        "git_metadata_status": git_status,
        "dependency_file": "requirements-ai.txt",
        "dependency_file_sha256": requirements_hash,
    }