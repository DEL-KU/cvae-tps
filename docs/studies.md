# Design studies

After [setup](../README.md#quick-start), run these commands from the repository root.
Replace `python` with `.\run.ps1` on Windows or `bash run.sh` on Linux and WSL.

## Run a study

| Study | Command |
| --- | --- |
| Material and thickness | `python -m studies 1` |
| Temperature dependence | `python -m studies 2` |
| Layer sequencing | `python -m studies 3` |
| Graded insulation | `python -m studies 4` |

Add `--quick` for a short run or `--compare` to compare a full run with the
[reference results](../artifacts/). Each study prints its output directory under `runs/`.

## Plot saved results

After installing the [plotting dependencies](workflows.md#plotting), choose a command
below. Figures are saved under `runs/`.

| Figure | Command |
| --- | --- |
| Optimized configurations | `python -m studies.example_01_material_and_thickness.plot_configurations --compute-snapshots` |
| Optimization convergence | `python -m studies.example_01_material_and_thickness.plot` |
| Material trajectories | `python -m studies.example_01_material_and_thickness.plot_trajectories` |
| Temperature dependence | `python -m studies.example_02_temperature_dependence.plot` |
| Layer sequencing | `python -m studies.example_03_layer_sequencing.plot --compute-history` |
| Graded insulation | `python -m studies.example_04_graded_insulation.plot` |
| Knot positions | `python -m studies.example_04_graded_insulation.knot_positions` |

## Graded insulation and grayness limits

Regenerate the figures and animations from saved results.

```bash
python -m studies.example_04_graded_insulation.plot --results artifacts/example_04_graded_insulation/grayness.json
```
