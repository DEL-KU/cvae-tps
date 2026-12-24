"""Shared second stage, run by the pinned interpreter in .tools."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = sys.platform == "win32"
PLATFORM = "windows" if WINDOWS else "linux"
TOOLS = ROOT / ".tools" / PLATFORM
UV = TOOLS / ("uv.exe" if WINDOWS else "uv")
ENV = ROOT / (".venv-win" if WINDOWS else ".venv-linux")
PYTHON = ENV / ("Scripts/python.exe" if WINDOWS else "bin/python")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--petsc", action="store_true")
    args = parser.parse_args()
    if WINDOWS and (args.petsc or args.gpu):
        parser.error("Use bash setup.sh in Linux/WSL for GPU or PETSc.")
    if not Path(sys.executable).resolve().is_relative_to(TOOLS / "python"):
        parser.error("Expected the repository-local Python. Run setup.ps1 or setup.sh.")
    if ENV.is_symlink() or ENV.is_junction() or (ENV.exists() and not (ENV / "pyvenv.cfg").is_file()):
        parser.error(f"Refusing to replace an unrecognized directory or link: {ENV}")

    os.chdir(ROOT)
    # The locked PETSc metadata is part of this checkout's pyproject.toml.
    for name in ("UV_CONFIG_FILE", "UV_NO_CONFIG", "UV_SYSTEM_PYTHON", "UV_NO_PROJECT"):
        os.environ.pop(name, None)
    cache = ROOT / ".cache" / PLATFORM
    os.environ.update(
        XDG_CACHE_HOME=str(cache / "xdg"),
        PIP_CACHE_DIR=str(cache / "pip"),
        UV_PROJECT_ENVIRONMENT=str(ENV),
        UV_LINK_MODE="copy",
        UV_PYTHON_DOWNLOADS="never",
        PYTHONNOUSERSITE="1",
        PIP_REQUIRE_VIRTUALENV="1",
    )
    extras = ["--extra", "test", "--extra", "plot"]
    if args.petsc:
        os.environ.setdefault("PETSC_CONFIGURE_OPTIONS",
                              "--with-mpi=0 --with-fc=0 --with-debugging=0 "
                              "--download-f2cblaslapack=1 --with-make-np=4")
        extras.extend(["--extra", "petsc"])
    if args.gpu:
        extras.extend(["--extra", "gpu"])

    if args.clean:
        # Check the lock before clearing the previously usable environment.
        subprocess.run([UV, "lock", "--check", "--python", sys.executable], check=True)
        subprocess.run([UV, "venv", "--clear", "--python", sys.executable, ENV], check=True)
    sync = [UV, "sync", "--locked", "--python", sys.executable, *extras]
    if args.petsc:
        # PETSc is both a runtime dependency and a build dependency of petsc4py.
        # Finish its native build before the isolated build can race for its
        # cache lock. Keep any existing bindings until the final exact sync.
        subprocess.run([*sync, "--no-install-package", "petsc4py", "--inexact"], check=True)
    subprocess.run(sync, check=True)
    if not args.gpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    subprocess.run(
        [PYTHON, "-I", "scripts/run_local.py", "scripts/check_env.py", *sys.argv[1:]],
        check=True,
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
