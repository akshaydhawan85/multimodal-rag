"""Path guard: only folders inside the allowed roots may be ingested or served from."""
import os


class Rejected(ValueError):
    """The input was refused; the message is safe to show to the user."""


def inside(path: str, root: str) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or os.path.commonpath([path, root]) == root


def resolve_allowed_path(path: str, allowed_roots: list[str]) -> str:
    if not path or "\x00" in path:
        raise Rejected("a folder path is required")
    real = os.path.realpath(os.path.expanduser(path))
    if not os.path.isdir(real):
        raise Rejected("not a folder")
    if not any(inside(real, r) for r in allowed_roots):
        raise Rejected("that folder is outside the allowed roots (set MMRAG_ALLOWED_ROOTS)")
    return real
