"""Fixed-duration full-catalog training and deterministic physical evaluation."""
import json
from pathlib import Path
import shutil
import jax
import jax.numpy as jnp
import numpy as np
from cvae_tps.cvae.augmentation import load_inputs
from cvae_tps.cvae.expanded import write_csv
from cvae_tps.cvae.cross_validation import host_metrics, make_training_functions
from cvae_tps.cvae.persistence import (load_model, save_model, matches_normalization,
                                       normalization_record, parameter_count, sha256, write_json)
from cvae_tps.cvae.training import validate_training_batch
from cvae_tps.cvae.trajectory_data import MaterialTrajectory, TrajectoryNormalization, prepare_batch
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE
from cvae_tps.material_models.table_curves import evaluate_curve
from cvae_tps.material_models.catalog import load_catalog
from cvae_tps.paths import ROOT
REFERENCE = 298.15
PROPERTIES = ('k','cp','rho')

def prepare_data(catalog, normalization=None):
    """Fit preprocessing to all catalog identities, preserving their saved order."""
    trajectories = []
    for material in catalog['materials']:
        s = material['samples']
        trajectories.append(MaterialTrajectory(material['model_id'],s['temperature_K'],
            np.column_stack((s['k_W_mK'],s['cp_J_kgK'])),s['rho_kg_m3'],
            tuple(material['temperature_range_K']),s['valid_mask']))
    if len(trajectories)!=35 or len({t.material_id for t in trajectories})!=35:
        raise ValueError('Expected the 35 unique prepared identities')
    if any(len(t.temperature)!=64 for t in trajectories):
        raise ValueError('Expected the existing 64 samples per material')
    if normalization is None:
        normalization = TrajectoryNormalization.fit(trajectories)
    batch = prepare_batch(trajectories,normalization)
    validate_training_batch(batch)
    return normalization,batch


def fit_seed(model,functions,batch,normalization,settings,seed):
    initialize,get_parameters,advance,measure = functions
    initialization_key,sampling_key = jax.random.split(jax.random.key(seed))
    state = initialize(model.initialize(initialization_key))
    block = settings['record_every']
    for step in range(0,settings['steps']+1,block):
        if step:
            state = advance(step-block,state,batch,settings['architecture']['beta'],sampling_key)
        parameters = get_parameters(state)
        metrics = host_metrics(measure(parameters,batch,normalization.log_scale,settings['architecture']['beta']))
        if step%1000==0:
            print(f'Seed {seed}, step {step}: reconstruction={metrics["losses"]["reconstruction"]:.8g}',flush=True)
    return parameters, metrics


def train_final(prepared,output):
    """Reproduce three fits, retaining only the primary model and all seed statistics."""
    jax.config.update('jax_enable_x64',True)
    plan = json.loads((prepared/'training_plan.json').read_bytes())
    model = TrajectoryVAE(plan['architecture']['latent_dim'], tuple(plan['architecture']['hidden_sizes']))
    catalog_path = prepared/plan['catalog_file']
    if sha256(catalog_path)!=plan['catalog_sha256']:
        raise ValueError('Prepared catalog hash changed')
    catalog = json.loads(catalog_path.read_text())
    inputs,hashes = load_inputs(ROOT)
    if hashes!=catalog['input_sha256']:
        raise ValueError('Catalog provenance differs from current source inputs')
    architecture = dict(latent_dim=3,hidden_sizes=[32],activation='silu',beta=.001)
    summary = json.loads((prepared/'summary.json').read_bytes())
    if (plan['architecture']!=architecture or plan['steps']!=summary['final_duration']['median']
            or plan['steps']!=9000 or plan['parameter_count']!=783):
        raise ValueError('Prepared architecture or duration differs')
    if (plan['optimizer'],plan['learning_rate'],plan['optimizer_parameters'])!=('Adam',.001,dict(b1=.9,b2=.999,eps=1e-8)):
        raise ValueError('Existing optimizer settings differ')
    if jax.__version__!=plan['jax_version']:
        raise ValueError('Use the recorded JAX runtime')
    normalization,batch = prepare_data(catalog)
    recorded = {k: plan['preprocessing'][k] for k in normalization_record(normalization)}
    if not matches_normalization(normalization, recorded):
        raise ValueError('Preprocessing differs')
    output.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(catalog_path,output/'catalog.json')
    functions = make_training_functions(model,plan['learning_rate'],plan['record_every'])
    errors,excluded,run_summary = [],[],[]
    for seed in plan['training_seeds']:
        parameters,metrics = fit_seed(model,functions,batch,normalization,plan,seed)
        metadata = {**plan,'seed':seed}
        report = evaluate_final(output,parameters=parameters,metadata=metadata)
        errors.extend(report['material_errors'])
        run_summary.append(dict(seed=seed,primary=seed==plan['seed'],steps=plan['steps'],
            **metrics['losses'],active_coordinates=[i+1 for i,v in enumerate(metrics['posterior_mean_variance']) if v>.01]))
        if seed==plan['seed']:
            save_model(output/'model.pt',parameters,metadata)
            write_csv(output/'latent_coordinates.csv',report['latent_coordinates'])
            excluded = report['enthalpy_exclusions']
    write_json(output/'training_plan.json', plan)
    material_errors = {str(seed):{} for seed in plan['training_seeds']}
    for row in errors:
        material_errors[str(row['seed'])].setdefault(row['material_id'],{})[
            row['interval']+'/'+row['property']] = row['RRMS_percent']
    summary['final_35'] = dict(run_summary=run_summary,summary=summarize(errors),
        material_errors_RRMS_percent=material_errors,enthalpy_exclusions=excluded)
    write_json(output/'summary.json',summary)


def temperature_grids(bounds, count=64):
    lower, upper = bounds
    grids = dict(full=np.linspace(lower, upper, count))
    if upper >= REFERENCE:
        grids['above_reference'] = np.linspace(max(lower, REFERENCE), upper, count)
    return grids


def relative_rms_error(source, reconstructed, temperature=None):
    """Percentage RMS of pointwise relative errors; optionally exclude Tref."""
    source, reconstructed = np.asarray(source), np.asarray(reconstructed)
    keep = np.ones(source.shape, dtype=bool) if temperature is None else np.asarray(temperature) != REFERENCE
    if not keep.any() or np.any(source[keep] == 0):
        raise ValueError('Relative error needs nonzero source values at retained temperatures')
    if not np.isfinite(source).all() or not np.isfinite(reconstructed).all():
        raise ValueError('Nonfinite source or reconstruction')
    return float(100 * np.sqrt(np.mean(((reconstructed[keep]-source[keep])/source[keep])**2)))


def enthalpy_increment(cp, temperature, bounds, order=64):
    """GaussÃ¢â‚¬â€œLegendre integration from Tref to each T, including negative increments."""
    temperature = np.asarray(temperature)
    if not bounds[0] <= REFERENCE <= bounds[1]:
        raise ValueError('Supported interval does not contain the enthalpy reference')
    if np.any(temperature < bounds[0]) or np.any(temperature > bounds[1]):
        raise ValueError('Enthalpy query outside supported interval')
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half_width = (temperature-REFERENCE)/2
    queries = (temperature+REFERENCE)[:, None]/2 + half_width[:, None]*nodes
    values = np.asarray(cp(queries.ravel())).reshape(queries.shape)
    return half_width * (values @ weights)


def make_decoder(model, normalization):
    @jax.jit
    def decode(parameters, latent, bounds, temperature):
        thermal, density, _ = model.decode(parameters, latent[None],
            normalization.normalize_temperature(temperature)[None],
            normalization.normalize_temperature(bounds)[None])
        thermal, _ = normalization.inverse_properties(thermal, density)
        return thermal[0, :, 1]
    return decode


def property_group(material,prop):
    """Density is retained evidence even for a family-guided thermal identity."""
    prop = 'cp' if prop=='delta_h' else prop
    return 'family_guided' if prop in material['reconstructed_properties'] else 'source_supported'


def target_values(material,temperature,source_catalog):
    """Evaluate the frozen catalog laws; re-reference enthalpy only within support."""
    bounds = material['temperature_range_K']
    eligible = bounds[0]<=REFERENCE<=bounds[1]
    if material['population']=='original':
        model = source_catalog[material['model_id']]
        cp = np.asarray(model.enthalpy.derivative()(temperature))
        h = np.asarray(model.enthalpy(temperature)-model.enthalpy(REFERENCE)) if eligible else None
    else:
        cp = np.asarray(evaluate_curve(material['properties']['cp'],temperature))
        h_curve = material['properties']['h']
        h = np.asarray(evaluate_curve(h_curve,temperature)-evaluate_curve(h_curve,REFERENCE)) if eligible else None
    return cp,h


def summarize(errors,group_field='property_group'):
    rows = []
    for seed in (42,43,44,'all_seeds'):
        for interval,prop in [('full',p) for p in PROPERTIES]+[('above_reference','cp'),('above_reference','delta_h')]:
            for group in ('all','source_supported','family_guided'):
                selected = [r for r in errors if r['interval']==interval and r['property']==prop
                    and (seed=='all_seeds' or r['seed']==seed) and (group=='all' or r[group_field]==group)]
                if not selected:
                    continue
                values = np.array([r['RRMS_percent'] for r in selected])
                worst = selected[int(np.argmax(values))]
                seed_means = [np.mean([r['RRMS_percent'] for r in selected if r['seed']==s])
                              for s in sorted({r['seed'] for r in selected})]
                rows.append(dict(seed=seed,interval=interval,property=prop,group=group,
                    materials=len({r['material_id'] for r in selected}),evaluations=len(selected),
                    mean_RRMS_percent=float(values.mean()),maximum_RRMS_percent=float(values.max()),
                    seed_mean_SD_percent=float(np.std(seed_means,ddof=1)) if len(seed_means)>1 else None,
                    worst_material=worst['material_id'],worst_seed=worst['seed']))
    return rows


def evaluate_final(output, *, parameters=None, metadata=None):
    """Evaluate a final model without writing figures, reports, or result files."""
    jax.config.update('jax_enable_x64',True)
    if parameters is None:
        model,parameters,normalization,metadata = load_model(output/'model.pt')
    else:
        architecture = metadata['architecture']
        model = TrajectoryVAE(architecture['latent_dim'],tuple(architecture['hidden_sizes']))
        saved = metadata['preprocessing']
        normalization = TrajectoryNormalization(tuple(saved['temperature_bounds_K']),
            np.asarray(saved['log_mean']),np.asarray(saved['log_scale']))
    if metadata['steps']!=9000:
        raise ValueError('Expected fixed-duration final model')
    catalog = json.loads((output/'catalog.json').read_text())
    if sha256(output/'catalog.json')!=metadata['catalog_sha256']:
        raise ValueError('Catalog changed')
    if [m['model_id'] for m in catalog['materials']]!=metadata['preprocessing']['fitted_material_ids']:
        raise ValueError('Catalog identity order changed')
    _,batch = prepare_data(catalog,normalization)
    for path,key in [('data/properties_thermal_nonablative.json','database'),('data/material_model_manifest.json','manifest')]:
        if sha256(ROOT/path)!=catalog['input_sha256'][key]:
            raise ValueError('Source data changed')
    source_catalog = load_catalog(database_path=ROOT/'data/properties_thermal_nonablative.json')
    decode_cp = make_decoder(model,normalization)
    errors,latents,excluded = [],[],[]
    maximum_quadrature_difference = 0.
    for seed in (metadata['seed'],):
        prediction = model.forward(parameters,batch,batch['samples'][...,0])
        thermal,rho = normalization.inverse_properties(prediction['properties'],prediction['density'])
        mean,logvar = np.asarray(prediction['mean']),np.asarray(prediction['log_variance'])
        for index,material in enumerate(catalog['materials']):
            s = material['samples']
            identity_group = 'family_guided' if material['reconstructed_properties'] else 'source_supported'
            labels = dict(seed=seed,material_id=material['model_id'],material=material['material'],
                          family_id=material['family_id'],material_group=identity_group)
            latent = dict(**labels,material_state_id=material['material_state_id'],
                minimum_temperature_K=material['temperature_range_K'][0],maximum_temperature_K=material['temperature_range_K'][1])
            for j in range(3):
                latent.update({f'xi_{j+1}':float(mean[index,j]),f'log_variance_{j+1}':float(logvar[index,j]),
                    f'coordinate_KL_{j+1}':float(.5*(mean[index,j]**2+np.exp(logvar[index,j])-logvar[index,j]-1))})
            latents.append(latent)
            target = np.column_stack((s['k_W_mK'],s['cp_J_kgK'],np.full(64,s['rho_kg_m3'])))
            reconstructed = np.column_stack((np.asarray(thermal[index]),np.full(64,float(rho[index]))))
            for column,prop in enumerate(PROPERTIES):
                error = relative_rms_error(target[:,column],reconstructed[:,column])
                errors.append(dict(**labels,property=prop,property_group=property_group(material,prop),interval='full',
                    evaluation_temperatures=64 if prop!='rho' else 1,RRMS_percent=error))
            bounds = np.asarray(material['temperature_range_K'])
            temperature = temperature_grids(bounds)['above_reference']
            temperature = temperature[temperature>REFERENCE]  # Strictly above the requested reference.
            target_cp,target_h = target_values(material,temperature,source_catalog)
            def cp_model(t):
                return np.asarray(decode_cp(parameters,jnp.asarray(mean[index]),bounds,jnp.asarray(t)))
            predicted_cp = cp_model(temperature)
            errors.append(dict(**labels,property='cp',property_group=property_group(material,'cp'),
                interval='above_reference',evaluation_temperatures=len(temperature),
                RRMS_percent=relative_rms_error(target_cp,predicted_cp)))
            predicted_h = None
            if target_h is not None:
                predicted_h = enthalpy_increment(cp_model,temperature,bounds)
                coarse_h = enthalpy_increment(cp_model,temperature,bounds,order=32)
                difference = float(np.max(np.abs((predicted_h-coarse_h)/predicted_h)))
                maximum_quadrature_difference = max(maximum_quadrature_difference,difference)
                if difference>1e-7:
                    raise ValueError('Enthalpy quadrature did not converge')
                errors.append(dict(**labels,property='delta_h',property_group=property_group(material,'delta_h'),
                    interval='above_reference',evaluation_temperatures=len(temperature),
                    RRMS_percent=relative_rms_error(target_h,predicted_h,temperature)))
            else:
                excluded.append(dict(material_id=material['model_id'],material=material['material'],
                    minimum_temperature_K=float(bounds[0]),maximum_temperature_K=float(bounds[1]),
                    reason='Support does not contain the 298.15 K enthalpy reference'))
    return dict(summary=summarize(errors),material_errors=errors,
        latent_coordinates=latents,enthalpy_exclusions=excluded,
        quadrature_32_vs_64_maximum_relative_difference=maximum_quadrature_difference)


def verify_final(directory=ROOT/'artifacts/cvae'):
    """Compare the loaded checkpoint against saved errors and latent coordinates."""
    import csv
    model,parameters,normalization,metadata = load_model(directory/'model.pt')
    expected = json.loads((directory/'summary.json').read_text())['final_35']
    seed = metadata['seed']
    report = evaluate_final(directory)
    differences = []
    for row in report['material_errors']:
        saved = expected['material_errors_RRMS_percent'][str(seed)][row['material_id']][row['interval']+'/'+row['property']]
        np.testing.assert_allclose(row['RRMS_percent'],saved,rtol=1e-11,atol=1e-11)
        differences.append(abs(row['RRMS_percent']-saved))
    assert len(differences)==sum(len(v) for v in expected['material_errors_RRMS_percent'][str(seed)].values())
    for row in report['summary']:
        if row['seed']!=seed:
            continue
        saved = next(r for r in expected['summary'] if all(r[k]==row[k] for k in ('seed','interval','property','group')))
        for key in ('mean_RRMS_percent','maximum_RRMS_percent'):
            np.testing.assert_allclose(row[key],saved[key],rtol=1e-11,atol=1e-11)
    with (directory/'latent_coordinates.csv').open() as stream:
        saved_latents = list(csv.DictReader(stream))
    assert [r['material_id'] for r in saved_latents]==[r['material_id'] for r in report['latent_coordinates']]
    actual = np.array([[r[f'xi_{j}'] for j in (1,2,3)] for r in report['latent_coordinates']])
    saved = np.array([[float(r[f'xi_{j}']) for j in (1,2,3)] for r in saved_latents])
    np.testing.assert_allclose(actual,saved,rtol=1e-12,atol=1e-12)
    catalog = json.loads((directory/'catalog.json').read_text())
    _,batch = prepare_data(catalog,normalization)
    metrics = host_metrics(make_training_functions(model)[-1](parameters,batch,normalization.log_scale,metadata['architecture']['beta']))
    saved_run = next(r for r in expected['run_summary'] if r['seed']==seed)
    for name,value in metrics['losses'].items():
        np.testing.assert_allclose(value,saved_run[name],rtol=1e-11,atol=1e-11)
    return dict(materials=len(catalog['materials']),seed=seed,parameters=parameter_count(parameters),
        reconstruction_errors_checked=len(differences),maximum_RRMS_difference_percent=max(differences),
        maximum_latent_difference=float(np.max(np.abs(actual-saved))),
        reconstruction_loss=metrics['losses']['reconstruction'],checkpoint_and_metadata_loaded=True)
