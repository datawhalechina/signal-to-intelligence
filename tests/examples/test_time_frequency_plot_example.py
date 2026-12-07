"""Run the time–frequency plot without removed SciPy wavelet APIs."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_plot_script_works_without_removed_scipy_interfaces(tmp_path):
    (tmp_path / "assets").mkdir()
    script = ROOT / "code/ch01_dsp/time_freq_analysis.py"
    # Simulate the missing APIs even on workstations with older SciPy installed.
    command = (
        "import sys,runpy; import scipy.signal as s; import matplotlib; "
        "matplotlib.use('Agg'); "
        "[s.__dict__.pop(name,None) for name in ('cwt','ricker')]; "
        f"sys.path.insert(0,{str(script.parent)!r}); runpy.run_path({str(script)!r},run_name='__main__')"
    )
    subprocess.run([sys.executable, "-c", command], cwd=tmp_path, check=True,
                   capture_output=True, text=True, timeout=60)
    assert (tmp_path / "assets/ch01_time_freq_comparison.png").is_file()
