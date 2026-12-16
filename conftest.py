"""Keep pytest's project-local temporary tree out of a release package."""
from pathlib import Path
import shutil


def pytest_sessionfinish(session, exitstatus):
    root = Path(session.config.rootpath)
    shutil.rmtree(root / ".release-test-temp", ignore_errors=True)
    shutil.rmtree(root / ".pytest_cache", ignore_errors=True)
    for cache in root.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
