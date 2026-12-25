"""Compare the packed JAX evaluator on CPU and GPU without running the optimizer."""

import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import jax
import numpy as np

from cvae_tps.cvae.persistence import sha256
from cvae_tps.paths import ROOT, output_directory
from studies.example_03_layer_sequencing.run import CONTINUOUS_COUNTS, Study, scalability_starts


def measure(fn, inputs, device, repeats):
    """Keep inputs resident and synchronize both array outputs and convergence checks."""
    args = jax.device_put(inputs, device)
    jax.block_until_ready(args)
    start = perf_counter()
    executable = fn.lower(*args).compile()
    compile_s = perf_counter() - start

    def call():
        result = jax.block_until_ready(executable(*args))
        jax.effects_barrier()
        return result

    for _ in range(2):
        result = call()
    if any(x.device != device or x.dtype != np.float64 for x in jax.tree.leaves(result)):
        raise RuntimeError(f"Expected float64 outputs on {device}")
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = call()
        samples.append(perf_counter() - start)
    return jax.device_get(result), dict(compile_s=compile_s, samples_s=samples,
                                        median_s=float(np.median(samples)))


def validate(result, study):
    values, (history, _) = result[:2]
    if not all(np.isfinite(x).all() for x in jax.tree.leaves(result)):
        raise ValueError("Nonfinite response or derivative")
    heat = np.cumsum(np.diff(study.times) * history.heat_in, axis=-1)
    stored = history.stored_energy
    imbalance = np.abs(heat - (stored[..., 1:] - stored[..., :1])).max()
    relative = float(imbalance / (np.diff(study.times) @ study.flux[1:]))
    if relative >= 1e-10:
        raise ValueError(f"Energy balance failed ({relative:g})")
    return dict(relative_energy_error=relative,
                mass_kg_m2=np.atleast_1d(values[..., 0] * study.mass_scale).tolist(),
                peak_K=np.atleast_1d(history.temperature[..., -1].max(axis=-1)).tolist())


def compare(reference, result):
    """Use the tolerances of the Example 3 packed vs reference checks."""
    values, (history, extrema), *jac = result
    expected, (baseline, limits), *derivatives = reference
    np.testing.assert_allclose(values, expected, atol=6e-11, rtol=0.)
    np.testing.assert_allclose(extrema, limits, atol=2e-8, rtol=0.)
    np.testing.assert_allclose(history.temperature, baseline.temperature, atol=2e-8, rtol=0.)
    errors = dict(max_temperature_delta_K=float(np.max(abs(history.temperature - baseline.temperature))))
    if len(jac) != len(derivatives):
        raise ValueError("Missing CPU or GPU Jacobian")
    if jac:
        np.testing.assert_allclose(jac[0], derivatives[0], atol=2e-9, rtol=2e-6)
        errors['max_jacobian_delta'] = float(np.max(abs(jac[0] - derivatives[0])))
    return errors


def benchmark(layers, repeats, cpu_only):
    jax.config.update('jax_enable_x64', True)
    jax.config.update('jax_enable_compilation_cache', False)
    devices = [jax.devices('cpu')[0]]
    if not cpu_only:
        devices.append(jax.devices('gpu')[0])  # Fail explicitly if CUDA is unavailable.
    config = json.loads((ROOT / 'configs/tps_optimization.json').read_bytes())
    report = dict(layers=layers, repeats=repeats, warmups=2, precision='float64',
                  jax=jax.__version__, platform=platform.platform(),
                  environment={key: os.environ.get(key) for key in (
                      'XLA_FLAGS', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'OMP_NUM_THREADS',
                      'OPENBLAS_NUM_THREADS')},
                  checkpoint_sha256=sha256(ROOT / config['checkpoint_directory'] / 'model.pt'),
                  devices={}, cpu_over_gpu={})
    reference = {}
    for device in devices:
        with jax.default_device(device):
            study = Study(count=layers)
            evaluator = study.evaluator
            if evaluator.stack.backend != 'packed':
                raise RuntimeError('The benchmark requires the packed tridiagonal solver')
            starts = np.stack([study.start(p) for p in scalability_starts(layers)])
            if device.platform == 'cpu':
                report.update(nodes=int(study.elements.sum()+1), time_steps=len(study.times)-1,
                              starts=starts.tolist(), single_start=len(starts))
            else:
                np.testing.assert_array_equal(starts, report['starts'])
            rows = {}
            report['devices'][device.platform] = dict(name=device.device_kind, measurements=rows)
            print(f"{device.platform} | {device.device_kind} | {report['nodes']} nodes", flush=True)
            for name, fn in [('forward', evaluator._response),
                             ('forward_adjoint', evaluator._response_and_jacobian)]:
                single = None
                for batch in (False, True):
                    label = name + ('_batch' if batch else '')
                    solve = jax.jit(jax.vmap(fn, in_axes=(0, None))) if batch else fn
                    designs = starts if batch else starts[-1]
                    result, row = measure(solve, (designs, study.flux), device, repeats)
                    row.update(validate(result, study), designs=len(starts) if batch else 1)
                    if batch:
                        compare(single, jax.tree.map(lambda x: x[-1], result))
                    else:
                        single = result
                    if device.platform == 'cpu':
                        reference[label] = result
                    else:
                        row.update(compare(reference[label], result))
                        cpu = report['devices']['cpu']['measurements'][label]
                        report['cpu_over_gpu'][label] = cpu['median_s'] / row['median_s']
                    rows[label] = row
                    print(f"  {label} | median {row['median_s']*1000:.2f} ms | "
                          f"compile {row['compile_s']:.2f} s", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=int, choices=CONTINUOUS_COUNTS, default=4)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--cpu-only', action='store_true', help='Check the benchmark without CUDA')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    output = output_directory(args.output, 'example_03_layer_sequencing/devices')
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'devices.json'
    if path.exists():
        parser.error(f'{path} already exists')
    report = benchmark(args.layers, args.repeats, args.cpu_only)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for label, ratio in report['cpu_over_gpu'].items():
        print(f"{label} | CPU time / GPU time = {ratio:.3f}")
    print(f"Results saved to {path}")


if __name__ == '__main__':
    main()
