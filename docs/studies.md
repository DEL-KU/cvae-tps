# Design studies

Run these commands from the repository root after [setup](../README.md#quick-start).
Replace `python` with `.\run.ps1` on Windows or `bash run.sh` on Linux and WSL.
Each study prints its run directory and saves `run.json` with the study results.
The [reference data](../artifacts/) includes the trained model and comparison results.

```bash
python -m studies --list
python -m studies 3
python -m studies 3 --compare
```

Use any of the four IDs, with an optional leading zero. A comparison runs the
example once in a fresh directory and writes `comparison.csv` beside the
computed files. It reports signed numerical differences, categorical matches,
and missing cases. Timing is informational. Exit codes are 0 for a match,
1 for a discrepancy, and 2 for an incomplete comparison. Use `--quick` for a reduced run. Combining it with `--compare` returns 2
because a reduced run covers only part of the reference. Historical results can
differ from a new run in measures such as stopping reason or feasibility
when an optimum lies on a numerical tolerance boundary.

| Example | Full commands | Inputs and outputs | Reduced run |
| --- | --- | --- | --- |
| 1 · Material and thickness | `python -m studies 1` / `python -m studies 1 --compare` | Saved model and TPS settings. Screens five starts, compares three strategies at three starts, and saves designs, iteration histories, timing, and verification. | Three strategies for one selected start |
| 2 · Temperature dependence | `python -m studies 2` / `python -m studies 2 --compare` | Matched starting designs and equal-energy pulses of 60, 120, and 240 s. Runs 18 coarse cases, refinement, selected SLSQP refinements, and source reevaluation of six selected designs. | Gradient and fixed-source verification |
| 3 · Layer sequencing | `python -m studies 3` / `python -m studies 3 --compare` | Six-layer baseline. Enumerates 160 sequences, runs five continuous starts for each of 2, 3, 4, 6, and 8 sublayers, and saves source-checked designs, physical interfaces, and timing. | Homogeneous enumeration and one two-sublayer start |
| 4 · Graded insulation | `python -m studies 4` / `python -m studies 4 --compare` | Rebuilds the discrete benchmark, refines the spline, fits and projects both knot layouts, then tightens the grayness limit for clustered knots. | Checks projection at exponent 1 with freshly generated weights |

In CPU verification runs, Examples 1 and 2 took about one and
two and a half minutes. The full Example 3 search took roughly 45 minutes.
The high-exponent projection stages dominate Example 4's runtime. New files are written to
`runs/<task>/<run_id>/` by default. Use `--output PATH` to select an empty directory.

Examples 1 and 2 use a KS rear-temperature constraint with a 373 K limit and
5 K optimization margin. Examples 3 and 4 use the sampled peak over 3600 s
with the full-precision baseline limit of 346.26015505352183 K and absolute
feasibility tolerance of 1e-8 K. Optimization termination, stationarity,
and physical feasibility are recorded separately. The comparison uses
absolute thresholds of 1e-5 kg/m² for mass, 1e-3 K for peak temperature, and
1e-4 mm for thickness in Examples 1 and 2 or 1e-3 mm in Examples 3 and 4.
These thresholds resolve the reported mass gaps and interface positions while
allowing numerical variation from the solvers. Each run still applies its
original feasibility criteria. Material order and feasibility compare exactly.

Example 4 needs the supplied CVAE checkpoint, catalog, latent coordinates,
material data and configuration. It runs without any previous Example 3
or 4 results. The full run searches 52 sequences with one to three regions
and saves `refinement_seed.json` for the spline refinement. The independent
fits use three homogeneous starts and two random starts (2026 and 2027)
per knot layout. Each layout continues from its seed-2026 fit through
β = 1, 2, 4, 8, 16 and 32. The full run includes the independent grayness
study below in its own `grayness/` subdirectory.
The optional `--compare` reads retained results to check the earlier stages
through projection and discrete recovery.

## Graded insulation and grayness limits

```bash
python -m studies.example_04_graded_insulation.grayness
```

This command runs only the five grayness limits (0.2, 0.1, 0.05, 0.025,
0.0125). It starts with 25 mm of insulation and equal weights for all four
materials at each of the 15 control points. The cubic spline uses knots
clustered toward the hot face with exponent 1.8. The projection exponent
stays at 32 throughout. No prior optimization or stored design is needed.

MMA uses up to 80 iterations per limit. The move fraction is the configured
value divided by 32 to account for the projection slope at equal weights.
The optimization grid has 32 cells per knot span and twice the baseline
time resolution. The verification grid doubles both resolutions. The
lightest iterate satisfying the constraints on both grids initializes
the next limit. The report records feasibility and stationarity separately.

The command prints a fresh run directory under
`runs/example_04_graded_insulation/grayness/`. Use `--output PATH` to choose
a directory. The run writes the following files.

- `results.json` contains the inputs, accepted iterates, selected designs and refined checks.
- `figures/grayness-distribution.pdf` and `figures/grayness-mass-temperature.pdf` show material distribution and design performance.
- `figures/grayness-distribution.gif` shows up to 32 actual MMA iterates per limit, then holds the selected design with the refined values. Dashed lines mark the 10% and 90% pair-weight thresholds.
- `figures/grayness-mass-temperature.gif` adds each selected design's refined mass and peak rear temperature in sequence.

## Plot saved results

The following commands use the reference data by default. Each writes to a
new directory under `runs/`. See [plotting dependencies](workflows.md#plotting).

```bash
python -m studies.example_01_material_and_thickness.plot_configurations --compute-snapshots
python -m studies.example_01_material_and_thickness.plot
python -m studies.example_01_material_and_thickness.plot_trajectories
python -m studies.example_02_temperature_dependence.plot
python -m studies.example_03_layer_sequencing.plot --compute-history
python -m studies.example_04_graded_insulation.plot
python -m studies.example_04_graded_insulation.plot --projection
```

For fresh results, pass `--results PATH` with the run directory for Examples 1 and 2,
`scalability.json` for Example 3 or `results.json` for Example 4. Pass the standalone grayness run's
`results.json` to `python -m studies.example_04_graded_insulation.plot --results PATH`
to regenerate its PDFs and GIFs without rerunning the optimizer.

Example 1 writes the masses in Table 2 to the `comparison` rows of
`design_summary.csv`. The three plotting commands above produce Figures 13,
14 and 15 in order. For Figure 13, use `--snapshots PATH` to reuse saved
temperature snapshots. The example driver's `--plots` flag exports Figure 14.

Figure 15 uses the saved mass fields by default. To recompute both fields
and plot them, run

```bash
python -m studies.example_01_material_and_thickness.mass_contours insulation-projection --cache runs/fields/insulation.json
python -m studies.example_01_material_and_thickness.mass_contours backing-projection --cache runs/fields/backing.json
python -m studies.example_01_material_and_thickness.plot_trajectories --insulation-field runs/fields/insulation.json --backing-field runs/fields/backing.json
```

Example 3's architecture view uses `--compute-history` once, then
`--history PATH`. The default Example 3 plot displays the saved cost and
mass comparisons.

To regenerate the grayness panels from the saved continuation or draw the knot
layout, run either command independently.

```bash
python -m studies.example_04_graded_insulation.plot --results artifacts/example_04_graded_insulation/grayness.json
python -m studies.example_04_graded_insulation.knot_positions
```

## Temperature dependence and refinement

Each coarse result supplied a warm start for a continuation on the refined
grid with 16 insulation and 6 backing elements, and 1.5, 6, and 12 s time steps.
The sampled KS constraint uses the 1800 s design horizon and a 5 K reserve.
Five stalled MMA runs received the same full-space SLSQP fallback. Selection
ranks converged catalog vertices by areal mass, snaps weights within 10⁻⁸ of a
vertex, and checks the layer thickness bounds and refined KS
constraint. The catalog simulations continue to 3600 s to verify that the
1800 s prefix captured the rear-temperature peak. Physical feasibility uses
the actual peak and the 373 K limit.

Each heating-energy pair uses one constant-property design at fixed geometry
and with the same material pair under both property laws. The backward-Euler
energy partition integrates net absorbed energy and radiation net of ambient
back-radiation through the end of the pulse. The separate pulse control uses
the selected 120 s constant-property geometry under all three pulses.

Run `python -m studies.example_02_temperature_dependence.run --phase verify`
for the gradient and frozen-property checks. The `all` phase continues from the retained coarse warm starts. It runs
`refine`, `polish`, `select`, and `control` in order. To start a fresh refined
optimization, use a separate output directory.

```powershell
python -m studies.example_02_temperature_dependence.run --phase all --output runs/example_02_temperature_dependence/refined
python -m studies.example_02_temperature_dependence.plot --results runs/example_02_temperature_dependence/refined --output runs/example_02_temperature_dependence/plots
```

To regenerate the coarse starts too, run the following command and pass its
output directory as `--archive` to the same module with `--phase all`.

```powershell
python -m studies.example_02_temperature_dependence.run --phase coarse --output runs/example_02_temperature_dependence/coarse
```

### Reference files for Study 2

Paths are relative to `artifacts/example_02_temperature_dependence/`.

| Path | Contents |
| --- | --- |
| `configuration.json` | Study settings, resolved load and optimizer configuration, input hashes, and matched starts |
| `coarse_starts.json` | Reported design vectors, original starts, and convergence flags for all 18 coarse runs |
| `convergence.json` | All 18 refined MMA and five SLSQP outcomes, including stationarity, constraints, catalog certificates, and selection eligibility |
| `verification.json` | Centered finite-difference adjoint checks for both formulations and the independent frozen-catalog benchmark |
| `selected.json` | Six final designs with materials, layer thicknesses, areal masses, thermal feasibility, energy partition, and conservation checks |
| `pulse_control.csv` | Both property laws evaluated on the same AETB-8/PEKK-A geometry for all three pulses |
