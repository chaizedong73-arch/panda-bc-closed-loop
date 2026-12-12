"""Privacy checks for serialized artifact paths."""
from vla_loop.paths import REPO_ROOT, serialized_path


def test_repo_path_is_relative_posix():
    assert serialized_path(REPO_ROOT / "outputs" / "policy.pt") == "outputs/policy.pt"


def test_external_path_uses_basename(tmp_path):
    assert serialized_path(tmp_path / "private" / "policy.pt") == "policy.pt"


def test_parent_traversal_cannot_leak_external_path():
    assert serialized_path(REPO_ROOT / ".." / "private" / "policy.pt") == "policy.pt"
