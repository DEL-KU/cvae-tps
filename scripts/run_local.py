"""Run Python in the selected environment, with platform-local runtime caches."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
windows = sys.platform == "win32"
cache = root / ".cache" / ("windows" if windows else "linux")
tmp = cache / "tmp"
tmp.mkdir(exist_ok=True, parents=True)
os.chdir(root)
os.environ.pop("PYTHONHOME", None)
os.environ.pop("PYTHONPATH", None)
# DrvFS can't truncate pytest's unlinked temporary capture file on /mnt/c.
# Capture Python streams in memory while keeping temporary files in the repo.
pytest_options = f"-o cache_dir={cache.relative_to(root).as_posix()}/pytest"
if not windows and root.is_relative_to("/mnt") and "microsoft" in os.uname().release.lower():
    pytest_options += " --capture=sys"
os.environ.update(
    VIRTUAL_ENV=sys.prefix,
    PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
    PYTHONNOUSERSITE="1",
    PYTEST_ADDOPTS=pytest_options + " " + os.environ.get("PYTEST_ADDOPTS", ""),
    PYTHONPYCACHEPREFIX=str(cache / "pycache"),
    MPLCONFIGDIR=str(cache / "matplotlib"),
    XDG_CACHE_HOME=str(cache / "xdg"),
    CUDA_CACHE_PATH=str(cache / "cuda"),
    JAX_COMPILATION_CACHE_DIR=str(cache / "jax"),
    TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp),
)
command = [sys.executable, *sys.argv[1:]]
if windows:
    sys.exit(subprocess.call(command))
os.execv(sys.executable, command)
