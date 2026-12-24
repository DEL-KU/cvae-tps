# Environment setup and benchmarks

Windows and WSL 2 can share one checkout. Run these commands from its root
in the shell you want to use. Each setup needs internet on first use and
downloads checksum-verified uv and Python 3.14.6 into `.tools/`. No global
Python, pip, uv, PATH edits or administrator access are required.

**Windows x64 (PowerShell)**

```powershell
.\setup.ps1
.\run.ps1 -m studies --list
.\run.ps1 -m studies 4 --quick
```

**Linux x86-64 (Ubuntu or WSL 2)**

```bash
# From PowerShell in this repo, type wsl to open the same directory in Linux.
bash setup.sh
bash run.sh -m studies --list
bash run.sh -m studies 4 --quick
```

The setup scripts install the locked CPU, test and plotting dependencies,
then check the project import and compare a JAX float64 solve with SciPy.
Linux needs Bash, curl, GNU tar, gzip and sha256sum. WSL installation can
take several minutes on a mounted Windows drive. Use distinct output paths
for simultaneous runs that would otherwise share a destination.

| Task | PowerShell | Linux / WSL |
|---|---|---|
| Run the tests | `.\run.ps1 -m pytest` | `bash run.sh -m pytest` |
| Resync CPU dependencies | `.\setup.ps1` | `bash setup.sh` |
| Recreate this environment | `.\setup.ps1 -Clean` | `bash setup.sh --clean` |
| Optional activation | `.\.venv-win\Scripts\Activate.ps1` | `source .venv-linux/bin/activate` |

The launchers accept Python arguments without activation or automatic installs.
For every `python` command below, substitute `.\run.ps1` or `bash run.sh`.
They direct temporary files and common Python, Matplotlib, JAX and CUDA
caches to `.cache/windows/` or `.cache/linux/`. Directly activated Python
uses the same packages but inherits your shell's cache settings. Avoid bare
`uv run` and `uv sync` here, which default to a different `.venv`.

Clean rebuilds replace only the selected virtual environment. Close running
interpreters first. The other platform, tools, caches, results and any legacy
`.venv` or `.venv-wsl` stay intact. Keep the checkout in place or rerun setup
with the clean flag after moving it. Applications can still write to other
locations if instructed to do so.

The saved CVAE checks keep source hashes, material identities, property order
and temperature bounds exact. The log means and scales can differ by one
float64 step between Windows and Linux.

## Optional Linux features

```bash
bash setup.sh --gpu           # JAX CUDA 13
bash setup.sh --petsc         # PETSc CPU solver
bash setup.sh --gpu --petsc   # Both
```

Repeat the desired flags on each setup, including clean rebuilds. A plain
setup returns to the CPU baseline. PETSc builds from source and needs a C/C++
toolchain, make and network access for BLAS/LAPACK. Use `--backend petsc`
where supported. The GPU option targets [JAX on NVIDIA](https://docs.jax.dev/en/latest/installation.html)
and downloads several GB of libraries into the local install and cache.
It requires a compatible host driver. WSL 2 support is experimental. Setup
checks an actual GPU solve and fails if the requested device is unavailable.
Use `JAX_PLATFORMS=cpu bash run.sh -m studies 1` to force CPU execution
with GPU packages installed. Neither option installs drivers or OS packages.

## Compare JAX on CPU and GPU

After enabling CUDA in Linux or WSL, run the Example 3 benchmark on an idle
machine. Both devices use the same float64 tridiagonal solver and checkpoint.
The command checks the GPU results against the CPU and fails if a GPU is
unavailable. It does not launch an optimization.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
XLA_FLAGS=--xla_gpu_enable_command_buffer= \
bash run.sh -m studies.example_03_layer_sequencing.benchmark_devices
```

These settings allocate GPU memory on demand and disable XLA GPU command
buffers for this process. With the default command buffers, repeated
adjoint evaluation on an RTX PRO 3000 laptop GPU under WSL 2 failed with
`CUDA_ERROR_ILLEGAL_ADDRESS`. For CPU optimization with CUDA installed,
use `JAX_PLATFORMS=cpu bash run.sh -m studies 3`.

The default four-sublayer case has 271 nodes and 864 time steps. The single
design is the fifth (mixed-material) start. The batch evaluates all five
starting designs together with `jax.vmap`. Each measurement includes the
thermal history and, for the adjoint cases, the design Jacobian. Inputs are
already on the device. Timings are synchronized medians of five calls after
two warmups, with compilation reported separately. Batch times cover all
five designs. The optimization driver still advances each start separately.

Use `--layers` to change the sublayer count or `--cpu-only` for a smoke test.
The report under `runs/example_03_layer_sequencing/devices/` includes raw
timings, energy errors and cross-device differences. A CPU/GPU time ratio
above one indicates a faster GPU. These timings measure solver evaluations
and exclude the optimizer, screening and source verification.
