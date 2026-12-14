"""Advisory startup reporting for effective daemon storage paths."""

import logging
import os
import stat
from pathlib import Path

# The CLI's default Uvicorn configuration does not enable root INFO output.
logger = logging.getLogger("uvicorn.error.corengn.storage")


def _warn_storage_permissions(directories: set[Path], *, platform: str) -> None:
    if platform != "posix":
        if directories:
            logger.info("Storage permissions: ACLs not evaluated on this platform")
        return
    for directory in sorted(directories):
        try:
            mode = directory.stat().st_mode
        except FileNotFoundError:
            logger.debug("Storage permissions not checked for missing directory: %s", directory)
        except OSError:
            logger.warning("Could not check storage directory permissions: %s", directory)
        else:
            if mode & (stat.S_IRWXG | stat.S_IRWXO):
                logger.warning("Storage directory has group or other permission bits set: %s", directory)


def report_storage_paths(memory_db: Path | str, graph_paths: tuple[str, Path, Path]) -> None:
    """Log storage paths and warn about broad directory modes without changing them."""
    graph_db, graph_cache, graph_html = graph_paths
    directories: set[Path] = set()
    for label, configured_path, is_db in (
        ("Memory database", memory_db, True),
        ("Graph database", graph_db, True),
        ("Graph cache", graph_cache, False),
        ("Graph HTML", graph_html, False),
    ):
        if is_db and str(configured_path) == ":memory:":
            logger.info("%s: :memory:", label)
            continue
        path = Path(configured_path)
        try:
            path = path.resolve()
        except (OSError, RuntimeError):
            logger.warning("Could not resolve storage path for diagnostics: %s", path)
        logger.info("%s: %s", label, path)
        directories.add(path.parent if is_db else path)
    _warn_storage_permissions(directories, platform=os.name)
