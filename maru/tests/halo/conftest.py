"""These tests import Halo, which runs only in its image (its pinned torch and transformers on Python 3.12): where
Halo does not import they are not collected, and the core suite runs alone."""

try:
    import halo.environments.registry  # noqa: F401
except Exception:  # any stack but the image's fails Halo's import, and not always with an ImportError
    collect_ignore_glob = ["test_*.py"]
