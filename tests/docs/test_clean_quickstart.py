"""Check that a fresh checkout syncs assets before running tests."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def test_make_prepares_assets_before_documented_test_commands():
    for target in ("test", "test-cov", "test-docs"):
        result = subprocess.run(["make", "-n", target], cwd=ROOT, check=True,
                                capture_output=True, text=True)
        assert result.stdout.index("scripts/sync_assets.py") < result.stdout.index("python -m pytest")
