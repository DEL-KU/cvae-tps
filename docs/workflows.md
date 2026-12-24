# Scientific workflows

Run commands from the repository root. Replace `python` with `.\run.ps1` on
Windows or `bash run.sh` on Linux and WSL after [setup](../README.md#quick-start).
Generated files go under `runs/` by default. See the
[reference data](../artifacts/) for saved inputs and the [study guide](studies.md)
for design comparisons.

## Thermal and optimization examples

```bash
python -m workflows.thermal.thermal_response --no-plots
python -m workflows.optimization.optimize --mode simultaneous
```

The thermal command compares fixed properties at 298.15 K with source
interpolation for the RCG / LI-900 / RTV / Nomex SIP / RTV / Ti-6Al-4V stack.
It saves full temperature histories and an energy audit for the 60 kW/m²,
180 s squared-sine pulse. The optimization uses the retained trained model.
SciPy is available on Windows and Linux.

## Commands

| Task | Command from the repository root | Inputs and outputs |
| --- | --- | --- |
| Rebuild the material manifest | `python -m workflows.materials.build_material_model_manifest` | Source observations → candidate manifest in an isolated run |
| Fit and validate donor models | `python -m workflows.materials.fit_donor_models` and `python -m workflows.materials.validate_donor_transfers` | Canonical source curves and alternating-observation holdouts → library and error tables |
| Verify the saved CVAE | `python -m workflows.cvae.study_cvae --verify` | Retained checkpoint, catalog and preprocessing → reconstruction and coordinate checks |
| Prepare CVAE input | `python -m workflows.cvae.prepare_final_cvae` or `python -m workflows.cvae.build_augmented_folds` | Source models and donor library → final catalog or five fold summaries |
| Train a CVAE | `python -m workflows.cvae.study_cvae --train` or `python -m workflows.cvae.study_cvae --train --final` | Independent cross-validation sweeps or the final 35-material fit. Training is substantially slower than evaluation |
| Verify thermal numerics | `python -m workflows.verification.verify_solver --no-plots` | Manufactured conduction, radiation, energy, quadrature and sensitivity checks → CSVs |
| Verify linear or nonlinear solver cases | `python -m workflows.verification.verify_linear --backend scipy --no-plots` or `python -m workflows.verification.verify_nonlinear --backend scipy --no-plots` | Independent reference solutions → convergence reports and histories |
| Run one material or sizing optimization | `python -m workflows.optimization.optimize --mode simultaneous` | Use `thickness-only`, `material-only`, or `--enumerate-catalog` for the other modes |
| Run sequencing stages separately | `python -m studies.example_03_layer_sequencing.run --scalability --phase discrete` | Use `continuous` for continuous-only runs, `--resume --output PATH` to extend a discrete run, or `--layer-reversal` for the fixed-design order check |
| Run independent graded projection | `python -m studies.example_04_graded_insulation.run --power-continuation both` | Computes fresh 15-control fits. Use `--projection-seed PATH` only to reuse specific fits. |
| Run only the clustered grayness study | `python -m studies.example_04_graded_insulation.grayness` | One equal-weight start, fixed β = 32 and five decreasing limits. Produces two PDFs and two GIFs. |

## Material definitions

The [database](../data/properties_thermal_nonablative.json) holds the evidence
for 58 materials, including source conditions, units, interpolation rules
and enthalpy references. The [v2 manifest](../data/material_model_manifest.json)
indexes the 25 complete models. Each entry contains the model ID, its allowed
temperature interval in kelvin and references to the conductivity, heat
capacity and density records. The solver holds reference density constant
and forbids extrapolation beyond that interval.

Use `cvae_tps.material_models.manifest.load_manifest()` to inspect the
resolved definitions or `cvae_tps.material_models.catalog.load_catalog()`
to obtain solver materials. Both verify the database hash and check the
pairings and bounds. Keep the two JSON files together. Regenerate the
manifest from the database with the workflow above instead of editing it by hand.

## Trained CVAE

The saved catalog has 25 source-supported models and 10 family-guided models.
ULTEM 1000, 9075 and CRS 5001 use measured conductivity and heat capacity
over 298.15–448.15 K with nominal SABIC grade densities. All three participate
in donor selection and validation. The design examples use role-specific
candidate lists.

Five-fold validation holds out five source materials at a time. The other 20
are the only eligible donors in that fold. With split seed 42 and training
seeds 42–44, the 15 best checkpoints over 10,000 steps have a median of
**9,000 steps**. We train fresh on all 35 materials for that duration and
retain seed 42 for design. The model has three latent dimensions, one width-32
SiLU hidden layer per branch, KL weight 0.001 and 783 trainable parameters.

`artifacts/cvae/model.pt` is a pickle-free JAX/NumPy checkpoint. It embeds fitted
preprocessing, material order and the hash of its paired `catalog.json`.
`latent_coordinates.csv` and `summary.json` provide saved coordinates and
diagnostics. Use `cvae_tps.cvae.persistence.load_model` to load it. Source,
raw CVAE, and role-corrected properties are separate evaluation paths. Each
path honors the material's supported temperature interval.

<details>
<summary>Reproduce the validation sweeps and final fit from scratch</summary>

Use fresh output
directories for each sweep. The source baseline includes the selected model
and the larger comparison model. The expanded sweep covers all 13 settings.

```text
python -m workflows.cvae.study_cvae --train --source-only --settings configs/cvae_studies.json --configuration dz3_h32_beta0.001 --configuration dz6_h64x64_beta0.001 --output runs/source
python -m workflows.cvae.study_cvae --train --output runs/expanded
python -m workflows.cvae.validate_trajectories --source runs/source --expanded runs/expanded --output runs/validated
python -m workflows.cvae.study_cvae --train --final --prepared runs/validated --output runs/final
python -m workflows.cvae.study_cvae --verify --prepared runs/final
```

The validation command checks checkpoint hashes and paired folds, computes
the duration and interpolation diagnostics, and writes the catalog, training
plan and summary. To repeat only the final fit, omit `--prepared runs/validated`
to use the retained plan.

</details>

## Plotting

Plotting uses LaTeX with Computer Modern and requires `dvipng` for PNG exports.
The expanded Ashby and Example 2 PDF previews also use Poppler's `pdftoppm`.
The optional `workflows.thermal.nose_geometry` command requires CadQuery.

```bash
python -m workflows.thermal.thermal_response --from-history artifacts/thermal/histories.npz
python -m workflows.verification.verify_solver --from-results artifacts/verification/solver
python -m workflows.materials.plot_database_coverage
python -m workflows.materials.plot_donor_holdout
python -m workflows.materials.plot_expanded_ashby
python -m workflows.cvae.plot_cvae_sensitivity
python -m workflows.cvae.plot_encoded_latent_space
python -m workflows.cvae.plot_decoded_latent_space
python -m workflows.cvae.plot_rbf_correction
```

For optimization illustrations, run `python -m workflows.optimization.plot_multistart`
or `python -m workflows.optimization.mesh_spacing`. Export material coefficients
with `python -m workflows.materials.export_material_coefficients`.
