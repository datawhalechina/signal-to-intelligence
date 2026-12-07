"""Learner commands can write local results without regenerating tutorial images."""

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_quickstart_attention_writes_requested_png(tmp_path):
    png = tmp_path / "new" / "attention.png"
    result = subprocess.run(
        [sys.executable, str(ROOT / "code/ch04_transformer/self_attention.py"), "--output", str(png)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert "output: (8, 32)" in result.stdout
    assert png.is_file()


def test_tiny_lm_writes_trace_and_figure_to_same_directory(tmp_path):
    output_dir = tmp_path / "run1"
    subprocess.run(
        [sys.executable, str(ROOT / "code/ch05_llm_basics/tiny_attention_lm.py"),
         "--output-dir", str(output_dir)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert {path.name for path in output_dir.iterdir()} == {
        "trace.json", "ch05_tiny_attention_lm.png",
    }
    assert json.loads((output_dir / "trace.json").read_text())["generation"]
    assert not (tmp_path / "assets").exists()
