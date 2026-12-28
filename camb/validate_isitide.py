"""Validate finalized isitide emulators through desilike's ACECosmology on their held-out samples, against isitide's own outputs.

Usage: python camb/validate_isitide.py <root_dir> <base_dir> <engine> <cmb_engine> [--out validation.json]
where <base_dir>/<engine> holds the finalized isitide leaves and <base_dir>/<cmb_engine> the finalized Capse spectra.
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from desilike.base import build, get_params
from desilike.parameter import Parameter
from desilike.theories.primordial_cosmology import ACECosmology

from prepare_isitide import load_samples, no_wiggle

DESILIKE_NAMES = {'ln10As': 'logA', 'ns': 'n_s', 'ombh2': 'omega_b', 'tau': 'tau_reio', 'beta': 'beta', 'w0': 'w0_fld', 'wa': 'wa_fld', 'wp': 'wp'}
BACKGROUND = ['efunc', 'comoving_transverse_distance', 'Omega_cdm', 'Omega_de', 'growth_rate']


def held_out_samples(*engine_dirs):
    """The held-out samples every network of *engine_dirs* recorded at training, which must all be the same."""
    networks = [path for engine_dir in engine_dirs for path in sorted(engine_dir.iterdir()) if (path / 'nn_setup.json').is_file()]
    missing = [str(path) for path in networks if not (path / 'test_samples.json').is_file()]
    if missing:
        raise ValueError(f'no test_samples.json in {missing}: trained without the held-out samples of camb/prepare_isitide.py')
    held_out = {str(path): json.loads((path / 'test_samples.json').read_text())['samples'] for path in networks}
    if len({tuple(samples) for samples in held_out.values()}) != 1:
        raise ValueError(f'the networks hold out different samples: {held_out}')
    return held_out[str(networks[0])]


def sample_point(sample):
    """desilike parameters of a sample: today's omega_cdm, as a chain samples it."""
    params = sample['params']
    point = {DESILIKE_NAMES[name]: value for name, value in params.items() if name in DESILIKE_NAMES}
    return point | {'h': params['H0'] / 100., 'omega_cdm': sample['omch2']}


def cosmology(engine, base_dir, point, requirements=None, derived=()):
    """ACECosmology on *engine*, varying the parameters of *point* within the training ranges, with *derived* parameters."""
    ranges = ACECosmology.training_ranges(engine=engine, base_dir=base_dir)
    cosmo = ACECosmology(engine=engine, base_dir=base_dir, fiducial='DESI')
    params = get_params(cosmo)
    for name in point:
        prior = {'dist': 'uniform', 'limits': list(ranges[name])} if name in ranges else None
        if name not in params:
            params.set(Parameter(name, value=point[name], prior=prior))
        elif prior is not None:
            params[name].update(fixed=False, prior=prior)
        else:
            params[name].update(fixed=False)
    for name in derived:
        params.set(Parameter(name, value=0., derived=True))
    cosmo.update(params=params, requirements=requirements or {})
    pipe = build(cosmo)
    defaults = {param.name: float(param._value) for param in get_params(cosmo)}
    return cosmo, pipe, defaults


def summary(errors):
    errors = np.asarray(errors)
    return {'median': float(np.median(errors)), '68%': float(np.percentile(errors, 68)), 'max': float(np.max(errors))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root_dir', type=Path)
    parser.add_argument('base_dir', type=Path)
    parser.add_argument('engine')
    parser.add_argument('cmb_engine')
    parser.add_argument('--out', type=Path, default=None, help='JSON file for the summary and the per-sample errors')
    args = parser.parse_args()
    names = held_out_samples(args.base_dir / args.engine, args.base_dir / args.cmb_engine)
    samples = load_samples(args.root_dir, names=set(names))
    if len(samples) != len(names):
        raise ValueError(f'{len(names) - len(samples)} held-out samples are missing from {args.root_dir}')
    grids_dir = Path(str(args.root_dir) + '_grids')
    z_pk, k_pk, z_bg = (np.load(grids_dir / f'{name}.npy') for name in ('z_pk', 'k_pk', 'z_bg'))
    pk_now = no_wiggle(samples, z_pk, k_pk)
    ellmax = int(round(np.load(args.base_dir / args.cmb_engine / 'TT' / 'l.npy').max()))
    ell = np.arange(2, ellmax + 1)
    low_ell = ell <= 3000
    to_dl = ell * (ell + 1) / (2. * np.pi) * (2.7255e6)**2  # raw C_ell to D_ell in muK^2, at the T_cmb of desilike's DESI fiducial
    full_shape_k = (k_pk >= 0.01) & (k_pk <= 0.5)
    z_table = z_bg[1:]  # E = 1 and D_M = 0 at z = 0
    print(f'{len(samples)} held-out samples; ellmax {ellmax}, z_pk {z_pk[0]:g}-{z_pk[-1]:g}, k {k_pk[0]:g}-{k_pk[-1]:g} h/Mpc, z_bg <= {z_bg[-1]:g}')

    engine = {'harmonic': args.cmb_engine, 'fourier': args.engine, 'background': args.engine}
    requirements = {'harmonic.lensed_cl': [{'ellmax': ellmax}], 'harmonic.lens_potential_cl': [{'ellmax': ellmax}],
                    'fourier.pk': [{'of': 'delta_cb', 'z': z_pk, 'k': k_pk}], 'fourier.pk_now': [{'of': 'delta_cb', 'z': z_pk, 'k': k_pk}],
                    'thermodynamics.rs_drag': None} | {f'background.{name}': [{'z': z_table}] for name in BACKGROUND}
    cosmo, pipe, defaults = cosmology(engine, args.base_dir, sample_point(samples[0]), requirements,
                                      derived=('sigma8', 'theta_star', 'omega_cdm_early'))
    errors = {}

    def add(name, value):
        errors.setdefault(name, []).append(float(value))

    for sample, sample_pk_now in zip(samples, pk_now):
        point = sample_point(sample)
        _, deriveds = pipe(defaults | point, return_derived=True)
        h, path = point['h'], args.root_dir / sample['name']
        lensed = cosmo.get('harmonic.lensed_cl', ellmax=ellmax)
        emulated = {name.upper(): np.asarray(lensed[name])[2:] * to_dl for name in ('tt', 'te', 'ee')}
        emulated['PP'] = np.asarray(cosmo.get('harmonic.lens_potential_cl', ellmax=ellmax)['pp'])[2:] * (ell * (ell + 1))**2 / (2. * np.pi)
        true = {name: np.load(path / f'{name}.npy')[:ellmax - 1] for name in ('TT', 'TE', 'EE', 'PP')}
        for name in ('TT', 'TE', 'EE', 'PP'):
            difference = np.abs(emulated[name] - true[name])
            if name == 'TE':
                relative = difference / np.sqrt(true['TT'] * true['EE'])
                sigma = np.sqrt((true['TT'] * true['EE'] + true['TE']**2) / (2. * ell + 1.))
            else:
                relative = difference / np.abs(true[name])
                sigma = np.sqrt(2. / (2. * ell + 1.)) * np.abs(true[name])
            add(f'{name} rel, ell <= 3000', relative[low_ell].max())
            add(f'{name} rel, ell <= {ellmax}', relative.max())
            add(f'{name} / sigma_CV, ell <= 3000', (difference / sigma)[low_ell].max())
        for name, key, truth in [('P_cb', 'fourier.pk', sample['pk_cb']), ('pk_now', 'fourier.pk_now', sample_pk_now)]:
            relative = np.abs(np.array([cosmo.get(key, of='delta_cb', z=z, k=k_pk) for z in z_pk]) / truth - 1.)
            add(f'{name} rel, all k', relative.max())
            add(f'{name} rel, 0.01 <= k <= 0.5', relative[:, full_shape_k].max())
        table = sample['background'][:, 1:]  # D_M in Mpc/h, as desilike's
        for row, label in enumerate(['E', 'D_M', 'Omega_cdm', 'Omega_de', 'f']):
            difference = np.abs(np.asarray(cosmo.get(f'background.{BACKGROUND[row]}', z=z_table)) - table[row])
            if label == 'Omega_de':  # crosses zero in Models 2/4 at beta < 0
                add('Omega_de abs', difference.max())
            else:
                add(f'{label} rel', (difference / np.abs(table[row])).max())
        derived = json.loads((path / 'derived.json').read_text())
        add('r_drag rel', abs(float(cosmo.get('thermodynamics.rs_drag')) / (derived['rdrag'] * h) - 1.))
        add('sigma8 rel', abs(float(deriveds['sigma8']) / derived['sigma8'] - 1.))
        add('theta_* rel', abs(float(deriveds['theta_star']) / (derived['thetastar'] / 100.) - 1.))
        add('omch2_early rel', abs(float(deriveds['omega_cdm_early']) / sample['params']['omch2_early'] - 1.))
        add('ace_range', float(cosmo.training_range.value))

    # sigma8 logA check: d ln sigma8 / d logA = 1/2 (sigma8 / sqrt(A_s) does not depend on A_s), from the sigma8 leaf alone
    _, pipe8, defaults8 = cosmology({'background': args.engine}, args.base_dir, sample_point(samples[0]), derived=('sigma8',))
    log_sigma8 = jax.jit(lambda point: jnp.log(pipe8(point, return_derived=True)[1]['sigma8']))
    gradient = jax.jit(jax.grad(log_sigma8))
    dlogA = [float(gradient(defaults8 | sample_point(sample))['logA']) for sample in samples]
    dlogA_error = [abs(value - 0.5) for value in dlogA]

    print(f'{"quantity":34s} {"median":>10s} {"68%":>10s} {"max":>10s}   (per sample: worst over the grid)')
    results = {}
    for name, values in errors.items():
        results[name] = summary(values)
        print(f'{name:34s} {results[name]["median"]:10.2e} {results[name]["68%"]:10.2e} {results[name]["max"]:10.2e}')
    results['|dln sigma8/dlogA - 1/2|'] = summary(dlogA_error)
    print(f'd ln sigma8 / d logA (autodiff): min {min(dlogA):.6f}, max {max(dlogA):.6f}; max |. - 1/2| = {max(dlogA_error):.1e}')
    if args.out is not None:
        args.out.write_text(json.dumps({'samples': names, 'summary': results, 'per_sample': errors, 'dln_sigma8_dlogA': dlogA}, indent=1))
        print(f'written {args.out}')


if __name__ == '__main__':
    main()
