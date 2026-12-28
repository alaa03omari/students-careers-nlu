import stat

from .config import GENERATION_APPROVED_PATH, GENERATION_DRAFTS_PATH


def _require_race_safe_source_handling():
    raise RuntimeError(
        "Ordinary generation is on hold until race-safe source snapshots are available."
    )


def ordinary_source_paths():
    """Require independently provisioned, unlinked non-test source files."""
    sources = (
        (GENERATION_APPROVED_PATH, "approved"),
        (GENERATION_DRAFTS_PATH, "draft"),
    )
    for path, _ in sources:
        try:
            resolved = path.resolve(strict=True)
            metadata = path.stat()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Required non-test generation source is missing: {path}"
            ) from error
        if resolved != path.absolute() or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"Non-test generation source must be a regular, unlinked file: {path}")
        if metadata.st_nlink != 1:
            raise ValueError(f"Non-test generation source must not have hard links: {path}")
    _require_race_safe_source_handling()
    return sources
